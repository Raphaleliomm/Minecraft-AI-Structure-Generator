from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from app.constants import ALLOWED_GRID_SIZES, default_run_dir
from app.training_memory import (
    describe_generation_plan,
    plan_generation,
    transformer_generation_bytes,
)
from dataset import PromptTokenizer, VoxelTokenizer, save_schem, trim_token_grid
from model import SharedWeightVoxelTransformer


def parse_size(value: str) -> tuple[int, int, int]:
    """Parse a grid size string like '16,16,16' or '16x16x16'."""
    parts = tuple(int(v) for v in value.lower().replace("x", ",").split(","))
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Use X,Y,Z or XxYxZ")
    return parts


def _default_model_dir(model_size: str) -> Path:
    directory = default_run_dir(model_size)
    if model_size == "16" and not (directory / "model.pt").is_file():
        installed = directory.with_name("dit_pc16")
        if (installed / "model.pt").is_file():
            return installed
    return directory


def _cached_prompt(cache_dir: Path, prompt: str, encoder_name: str):
    """Read one row from the app's ragged hidden-state cache without loading Phi."""
    meta = json.loads((cache_dir / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("encoder_name") != encoder_name or meta.get("layout") != "ragged":
        raise ValueError(f"Expected a ragged prompt cache for {encoder_name}")
    # hidden_state_cache.py only stores the first 80 characters. At length
    # 80 we cannot distinguish an exact match from a truncated longer text.
    rows = meta["files"]
    index = next((i for i, row in enumerate(rows)
                  if row.get("prompt_preview") == prompt and len(prompt) < 80), None)
    if index is None:
        raise ValueError("No exact cached prompt (<80 characters). Use --encoder-dir for new prompts.")
    try:
        data = torch.load(cache_dir / "data.pt", map_location="cpu", weights_only=True, mmap=True)
    except TypeError as exc:
        raise ValueError("--prompt-cache requires a PyTorch version with torch.load(mmap=True)") from exc
    lengths = data["lengths"]
    hidden, mask = data["hidden_states"], data["attention_masks"]
    if (lengths.shape != (len(rows),) or (lengths <= 0).any()
            or int(lengths.sum()) != hidden.shape[0] or mask.shape != hidden.shape[:1]):
        raise ValueError("Inconsistent prompt cache layout")
    start = int(lengths[:index].sum())
    end = start + int(lengths[index])
    return hidden[None, start:end], mask[None, start:end]


def _condition(args, model, tokenizer):
    if not model.text_input_dim:
        if args.encoder_dir or args.prompt_cache:
            raise ValueError("This checkpoint has built-in text embeddings. Omit external encoder options.")
        ids = tokenizer.encode(args.prompt)
        if not (ids > 1).any():
            raise ValueError("No known prompt tokens. Try an English prompt from prompt_vocab.json.")
        return {"prompt_ids": ids.unsqueeze(0).to(args.device)}

    name = model.text_encoder_name
    if not name:
        raise ValueError("Checkpoint is missing text_encoder_name")
    if args.prompt_cache:
        hidden, mask = _cached_prompt(args.prompt_cache, args.prompt, name)
    else:
        # A portable checkpoint with learned embeddings never imports transformers.
        from app.transformer_encoder import FrozenTransformerEncoder, encoder_working_set_bytes
        if args.encoder_dir and not args.encoder_dir.is_dir():
            raise ValueError(f"Missing encoder directory: {args.encoder_dir}")
        # Encode one prompt on CPU and release the encoder before sampling, so
        # even a small GPU can run a checkpoint trained with a large text model.
        dtype = torch.float16 if encoder_working_set_bytes(name) > 2**30 else torch.float32
        encoder = FrozenTransformerEncoder(
            name, device="cpu", dtype=dtype,
            model_dir=str(args.encoder_dir) if args.encoder_dir else None,
            local_files_only=args.offline)
        output = encoder([args.prompt])
        hidden, mask = output["last_hidden_state"], output["attention_mask"]
    if (hidden.ndim != 3 or hidden.shape[-1] != model.text_input_dim
            or hidden.shape[:2] != mask.shape or not mask.any() or not torch.isfinite(hidden).all()):
        raise ValueError(f"Invalid or incompatible text features for {name}")
    return {"prompt_embeddings": hidden.to(device=args.device, dtype=torch.float32),
            "prompt_attention_mask": mask.to(args.device)}


@torch.inference_mode()
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate a Sponge .schem from a local voxel transformer.")
    parser.add_argument("prompt")
    parser.add_argument("--run-dir", type=Path,
                        help="Model folder. Defaults to runs/voxel_transformer_16, then runs/dit_pc16.")
    parser.add_argument("--output", type=Path, default=Path("generated.schem"))
    parser.add_argument("--seed", type=int, help="Random seed for repeatable sampling on the same device")
    parser.add_argument("--offline", action="store_true", help="Never download an external encoder")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--encoder-dir", type=Path, help="Local Hugging Face model and tokenizer directory")
    source.add_argument("--prompt-cache", type=Path,
                        help="App hidden-state cache for exact prompts shorter than 80 characters")
    parser.add_argument("--model-size", type=str, default=None,
                        choices=list(ALLOWED_GRID_SIZES.keys()),
                        help="Model size: 16 = 16x16x16, 32 = 32x32x32, 48 = 48x48x48, 64 = 64x64x64, 96 = 96x96x96, 128 = 128x128x128, 256 = 256x256x256")
    parser.add_argument("--grid-size", type=parse_size, default=None,
                        help="DEPRECATED: Use --model-size instead.")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--diffusion-steps", type=int, default=None,
                        help="Sampling steps for a diffusion transformer (default: trained steps)")
    parser.add_argument("--chunk-voxels", type=int, default=0,
                        help="Logits in Voxel-Chunks berechnen (0 = automatisch aus dem freien VRAM)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.diffusion_steps is not None and args.diffusion_steps < 1:
        parser.error("--diffusion-steps must be positive")
    if not args.prompt.strip():
        parser.error("Provide a non-empty prompt")
    requested = ALLOWED_GRID_SIZES.get(args.model_size, args.grid_size)
    if args.grid_size and args.grid_size != requested:
        parser.error("--model-size and --grid-size disagree")
    model_size = next((key for key, grid in ALLOWED_GRID_SIZES.items() if grid == requested), None)
    if not args.run_dir and requested and not model_size:
        parser.error("Custom grid sizes require --run-dir")
    run_dir = args.run_dir or _default_model_dir(model_size or "16")
    for name in ("model.pt", "prompt_vocab.json", "block_vocab.json"):
        if not (run_dir / name).is_file():
            parser.error(f"Missing {run_dir / name}. Pass the model folder with --run-dir.")

    checkpoint = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    grid_size = tuple(checkpoint["grid_size"])
    if requested and requested != grid_size:
        parser.error(f"Requested grid {requested} differs from checkpoint grid {grid_size}")
    if checkpoint.get("training_from_scratch") and not checkpoint.get("epoch") and not checkpoint.get("batch_step"):
        parser.error("This checkpoint only contains initial weights. Use a trained checkpoint.")
    prompt_tokenizer = PromptTokenizer.load(run_dir / "prompt_vocab.json")
    voxel_tokenizer = VoxelTokenizer.load(run_dir / "block_vocab.json")
    if (len(prompt_tokenizer.token_to_id) != checkpoint["text_vocab_size"]
            or voxel_tokenizer.vocab_size != checkpoint["block_vocab_size"]):
        parser.error("Vocabulary sizes differ from the checkpoint. Use files from the same run.")

    model = SharedWeightVoxelTransformer(
        text_vocab_size=checkpoint["text_vocab_size"],
        block_vocab_size=checkpoint["block_vocab_size"],
        grid_size=grid_size,
        d_model=checkpoint["d_model"],
        nhead=checkpoint.get("nhead", 8),
        num_layers=checkpoint["layers"],
        dim_feedforward=checkpoint.get("dim_feedforward", 1024),
        dropout=0.0,
        recurrent_depth=checkpoint.get("recurrent_depth", 1),
        moe_experts=checkpoint.get("moe_experts", 0),
        moe_active=checkpoint.get("moe_active", 1),
        text_input_dim=checkpoint.get("text_input_dim") or 0,
        text_encoder_name=checkpoint.get("text_encoder_name"),
        window_size=checkpoint.get("window_size", 0),
        ssa_topk=checkpoint.get("ssa_topk", 16),
        tread_ratio=checkpoint.get("tread_ratio", 0.25),
        voxel_mask_ratio=checkpoint.get("voxel_mask_ratio", 0.65),
        ssa_normalize=checkpoint.get("ssa_normalize", False),
        diffusion_steps=checkpoint.get("diffusion_steps", 0),
    ).to(args.device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    # Logits im Speicher begrenzen: der Ausgabekopf kostet Voxel *
    # block_vocab_size Werte (Grid 64^3 mit 17.690 Blockzustaenden waeren das
    # 18,5 GiB) - deshalb plant das CLI die Chunk-Groesse wie die GUI.
    attn_bytes, rest_bytes = transformer_generation_bytes(
        grid_size, 1, model.block_vocab_size, checkpoint["d_model"],
        checkpoint.get("nhead", 8), checkpoint["layers"],
        checkpoint.get("dim_feedforward", 1024),
        window_size=model.window_size,
        recurrent_depth=model.recurrent_depth if model.decoder is None else 1)
    plan = plan_generation(grid_size, model.block_vocab_size,
                           device=torch.device(args.device),
                           activation_bytes=attn_bytes + rest_bytes)
    del checkpoint
    if not plan.fits:
        raise SystemExit(describe_generation_plan(plan, "de"))
    chunk_voxels = min(args.chunk_voxels, plan.chunk_voxels) if args.chunk_voxels > 0 else plan.chunk_voxels
    print(f"Model {run_dir} on {args.device}, grid {grid_size}, up to {chunk_voxels} voxels per chunk")

    try:
        condition = _condition(args, model, prompt_tokenizer)
    except (ValueError, ImportError, OSError) as exc:
        parser.error(str(exc))
    if args.seed is not None:
        torch.manual_seed(args.seed)
    token_grid = trim_token_grid(model.generate(
        **condition, temperature=args.temperature, top_k=args.top_k,
        chunk_voxels=chunk_voxels, num_steps=args.diffusion_steps)[0].cpu())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save_schem(args.output, token_grid, voxel_tokenizer.id_to_block)
    print(f"Wrote {args.output} ({tuple(token_grid.shape)}, {int(token_grid.count_nonzero())} non-air blocks)")


if __name__ == "__main__":
    main()
