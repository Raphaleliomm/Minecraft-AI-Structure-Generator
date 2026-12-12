"""Resumable, fixed-shape Kaggle TPU training for the discrete voxel DiT."""
from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import MultiSourceSchematicDataset, PromptTokenizer, VoxelTokenizer
from model import VoxelTransformer
from app.dit_prompt_cache import DiTPromptCache
from app.dit_xla import backward_xla_loss
from app.grad_accum import iter_dit_diffusion_micro_batches


def verify_vocabularies(dataset, resume: Path) -> None:
    """IDs are ordered; block-entity type metadata is an unordered set."""
    blocks = VoxelTokenizer.load(resume / "block_vocab.json")
    prompts = PromptTokenizer.load(resume / "prompt_vocab.json")
    if dataset.voxel_tokenizer.block_to_id != blocks.block_to_id:
        raise ValueError("Checkpoint block IDs differ from dataset; refusing unsafe resume")
    if dataset.voxel_tokenizer.block_entity_types != blocks.block_entity_types:
        raise ValueError("Checkpoint block entity types differ from dataset")
    if (dataset.prompt_tokenizer.token_to_id != prompts.token_to_id or
            dataset.prompt_tokenizer.max_length != prompts.max_length):
        raise ValueError("Checkpoint prompt vocabulary differs from dataset")


def expand_model(checkpoint: dict, layers: int) -> tuple[VoxelTransformer, dict]:
    """Reuse existing layers and embeddings; initialize only added layers."""
    old_layers = int(checkpoint["layers"])
    if checkpoint.get("recurrent_depth", 1) != 1 or layers < old_layers:
        raise ValueError("Expansion requires a nonrecurrent checkpoint and at least its layer count")
    if not checkpoint.get("ssa_normalize") or checkpoint.get("diffusion_steps", 0) <= 0:
        raise ValueError("Expected a stabilized diffusion checkpoint")
    model = VoxelTransformer(
        checkpoint["text_vocab_size"], checkpoint["block_vocab_size"],
        tuple(checkpoint["grid_size"]), checkpoint["d_model"], checkpoint["nhead"],
        layers, checkpoint["dim_feedforward"], dropout=checkpoint.get("dropout", .1),
        recurrent_depth=1, window_size=checkpoint["window_size"],
        text_input_dim=checkpoint["text_input_dim"],
        text_encoder_name=checkpoint["text_encoder_name"],
        diffusion_steps=checkpoint["diffusion_steps"], ssa_normalize=True,
        tread_ratio=checkpoint.get("tread_ratio", .25),
        ssa_topk=checkpoint.get("ssa_topk", 16),
        voxel_mask_ratio=checkpoint.get("voxel_mask_ratio", .65))
    loaded = model.load_state_dict(checkpoint["model_state"], strict=False)
    expected = {key for key in model.state_dict()
                if key.startswith(tuple(f"decoder.layers.{i}." for i in range(old_layers, layers)))}
    if loaded.unexpected_keys or set(loaded.missing_keys) != expected:
        raise ValueError(f"Unexpected checkpoint keys: {loaded}")
    # Extra residual branches start at zero, avoiding a sudden random perturbation.
    # SSA still supplies its bounded 0.1 context in these new layers.
    for layer in model.decoder.layers[old_layers:]:
        for linear in (layer.self_attn.out_proj, layer.multihead_attn.out_proj, layer.linear2):
            torch.nn.init.zeros_(linear.weight)
            torch.nn.init.zeros_(linear.bias)
    metadata = {k: v for k, v in checkpoint.items()
                if k not in ("model_state", "optimizer_state", "scheduler_state")}
    metadata.update(layers=layers, ssa_normalize=True, loss=float("inf"))
    return model, metadata


def atomic_save(snapshot: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(snapshot, temporary)
    os.replace(temporary, path)


def fresh_model(dataset, layers=14):
    """Initialize every DiT weight from scratch using this dataset's vocabulary."""
    metadata = dict(
        grid_size=(32, 32, 32),
        text_vocab_size=len(dataset.prompt_tokenizer.token_to_id),
        block_vocab_size=len(dataset.voxel_tokenizer.id_to_block),
        d_model=128, nhead=4, layers=layers, dim_feedforward=384,
        recurrent_depth=1, window_size=8, ssa_normalize=True, diffusion_steps=20,
        lr_schedule="cosine", moe_experts=0, moe_active=1,
        text_encoder_name="Phi-3.5-mini", text_input_dim=3072,
        augmentation_diversity=0, allow_vertical_movement=False,
        epoch=0, loss=float("inf"), training_from_scratch=True,
        dropout=.1, tread_ratio=.25, ssa_topk=16, voxel_mask_ratio=.65,
        ssa_context_stop_gradient=True)
    model = VoxelTransformer(
        metadata["text_vocab_size"], metadata["block_vocab_size"],
        metadata["grid_size"], 128, 4, layers, 384, dropout=.1,
        recurrent_depth=1, window_size=8, text_input_dim=3072,
        text_encoder_name="Phi-3.5-mini", diffusion_steps=20, ssa_normalize=True)
    return model, metadata


def run(source_root, input_root="/kaggle/input", output_root="/kaggle/working",
        epochs=160, layers=14, from_scratch=True):
    import torch_xla.core.xla_model as xm
    from app.transformer_encoder import FrozenTransformerEncoder

    device = xm.xla_device()
    if xm.xla_device_hw(device) != "TPU":
        raise RuntimeError("A real TPU is required")
    torch.manual_seed(42)
    source_root, output_root = Path(source_root), Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    resume = source_root / "resume"
    checkpoint = (None if from_scratch else
                  torch.load(resume / "model.pt", map_location="cpu", weights_only=False))
    grid = (32, 32, 32) if from_scratch else tuple(checkpoint["grid_size"])
    dataset = MultiSourceSchematicDataset(
        [str(input_root)], target_size=grid, max_voxels=400000,
        augmentation_diversity=0, allow_vertical_movement=False, air_weight_factor=75,
        progress_callback=lambda done, total: print(f"Preparing {done}/{total}", flush=True)
        if done % 1000 == 0 or done == total else None)
    if not from_scratch:
        verify_vocabularies(dataset, resume)
    dataset.voxel_tokenizer.save(output_root / "block_vocab.json")
    dataset.prompt_tokenizer.save(output_root / "prompt_vocab.json")
    model, metadata = (fresh_model(dataset, layers) if from_scratch
                       else expand_model(checkpoint, layers))
    start_epoch = 1 if from_scratch else int(checkpoint["epoch"]) + 1
    if epochs < start_epoch:
        raise ValueError("Target epoch must exceed the saved epoch")
    print(f"Examples={len(dataset)} parameters={model.num_parameters:,} layers={layers} "
          f"epochs={start_epoch}..{epochs} from_scratch={from_scratch} "
          f"batch=16 lr=.002 wd=.01", flush=True)
    # A model.pt is an inference artifact. Never label random weights or an
    # unvalidated expansion as a completed training result.
    if not from_scratch and int(checkpoint["layers"]) == layers:
        atomic_save(checkpoint, output_root / "model.pt")
    del checkpoint
    gc.collect()

    encoder = FrozenTransformerEncoder("Phi-3.5-mini", device=device, dtype=torch.bfloat16)
    original_tokenizer = encoder.tokenizer

    class BucketTokenizer:
        def __getattr__(self, name):
            return getattr(original_tokenizer, name)

        def __call__(self, text, **kwargs):
            probe = original_tokenizer(text, padding=False, truncation=True, max_length=512)
            longest = max(len(row) for row in probe["input_ids"])
            bucket = next(x for x in (16, 32, 64, 128, 256, 512) if x >= longest)
            return original_tokenizer(text, **dict(kwargs, padding="max_length",
                                                   max_length=bucket, truncation=True))

    encoder.tokenizer = BucketTokenizer()
    cache = DiTPromptCache(
        (item.prompt for item in dataset.examples), encoder,
        progress=lambda done, total: print(f"Encoding {done}/{total}", flush=True)
        if done == 1 or done % 100 == 0 or done == total else None)
    del encoder
    gc.collect()
    xm.mark_step()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0, drop_last=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=(epochs - start_epoch + 1) * len(loader))
    best_loss = float("inf")
    start = time.time()

    def snapshot(epoch, loss, step):
        # xm.save transfers nested optimizer tensors to CPU as well.
        state = dict(metadata, model_state=model.state_dict(), epoch=epoch, loss=loss,
                     optimizer_state=optimizer.state_dict(), scheduler_state=scheduler.state_dict(),
                     planned_epochs=epochs, batch_step=step)
        return state

    def save_xla(state, name):
        path = output_root / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        xm.save(state, temporary)
        os.replace(temporary, path)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for micro, share in iter_dit_diffusion_micro_batches(batch, 1, model.diffusion_steps):
                target = micro["voxel_ids"].to(device).reshape(-1, model.num_voxels)
                hidden, attention = cache.batch(micro["prompt_text"], device=device, dtype=torch.bfloat16)
                sample = micro["sample_weight"].to(device).view(-1, 1)
                block = micro["per_block_weight"].to(device).view(-1, 1)
                air = micro["per_air_weight"].to(device).view(-1, 1)
                weights = torch.where(target == 0, air, block) * sample
                with torch.autocast("xla", dtype=torch.bfloat16):
                    loss = backward_xla_loss(
                        model, target, weights, prompt_embeddings=hidden,
                        prompt_attention_mask=attention, diffusion_mask=micro["diffusion_mask"],
                        diffusion_time=micro["diffusion_time"], chunk_voxels=512, grad_scale=share)
                xm.mark_step()
                batch_loss += float(loss.cpu()) * share
            if not math.isfinite(batch_loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}")
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
            norm_value = float(norm.cpu())
            if not math.isfinite(norm_value):
                raise FloatingPointError(f"Nonfinite gradient at epoch {epoch}, step {step}")
            xm.optimizer_step(optimizer, barrier=True)
            scheduler.step()
            running += batch_loss
            if step == 1 or step % 25 == 0 or step == len(loader):
                print(f"epoch={epoch}/{epochs} step={step}/{len(loader)} loss={running/step:.4f} "
                      f"grad_norm={norm_value:.4f} lr={scheduler.get_last_lr()[0]:.6g}", flush=True)
            # Save within long epochs too; epoch means last fully completed epoch.
            if step % 100 == 0:
                save_xla(snapshot(epoch - 1, running / step, step), "last.pt")
        mean = running / len(loader)
        state = snapshot(epoch, mean, 0)
        save_xla(state, "last.pt")
        if mean < best_loss:
            best_loss = mean
            save_xla(state, "model.pt")
        print(f"Epoch {epoch} loss={mean:.4f} elapsed={time.time()-start:.0f}s saved", flush=True)
