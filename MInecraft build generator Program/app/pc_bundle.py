"""Build and install an inference-only DiT ZIP for the local model registry.

Run with python -m app.pc_bundle. Only PyTorch and the local model code are
needed. The internal hashes detect corruption. Verify the archive hash against
a trusted source before installing a downloaded model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import re
import shutil
import tempfile
import zipfile

import torch

from model import VoxelTransformer


_FORMAT = "minecraft-dit-pc-v1"
_LIMITS = {"model.pt": 512 << 20, "block_vocab.json": 32 << 20,
           "prompt_vocab.json": 32 << 20, "manifest.json": 16 << 10}
_FILES = ("model.pt", "block_vocab.json", "prompt_vocab.json")


def _validate_name(name: str) -> None:
    # Also enforce Windows filename rules when building on Linux / Kaggle.
    if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", name)
            or name.endswith(".")
            or re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]",
                            name.split(".")[0], re.IGNORECASE)):
        raise ValueError(f"Invalid model name: {name!r}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _integer(data: dict, key: str, minimum: int, maximum: int) -> int:
    value = data.get(key)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"Invalid {key} in PC model")
    return value


def _validate_vocab(mapping: dict, required: dict, size: int, label: str) -> None:
    if (not isinstance(mapping, dict) or len(mapping) != size
            or any(not token or type(i) is not int for token, i in mapping.items())
            or set(mapping.values()) != set(range(size))
            or any(mapping.get(k) != i for k, i in required.items())):
        raise ValueError(f"Invalid {label} vocabulary or incompatible checkpoint")


def _check_vocabs(directory: Path, checkpoint: dict) -> None:
    blocks = json.loads((directory / "block_vocab.json").read_text(encoding="utf-8"))
    prompts = json.loads((directory / "prompt_vocab.json").read_text(encoding="utf-8"))
    if not isinstance(blocks, dict) or not isinstance(prompts, dict):
        raise ValueError("Invalid vocabularies")
    if (set(prompts) != {"token_to_id", "max_length"}
            or "block_to_id" in blocks and set(blocks) - {"block_to_id", "block_entity_types"}):
        raise ValueError("Unexpected vocabulary fields")
    _validate_vocab(blocks.get("block_to_id", blocks), {"minecraft:air": 0},
                    checkpoint["block_vocab_size"], "block")
    entities = blocks.get("block_entity_types", [])
    if not isinstance(entities, list) or not all(isinstance(s, str) for s in entities):
        raise ValueError("Invalid block entity types")
    _validate_vocab(prompts.get("token_to_id"), {"<pad>": 0, "<unk>": 1},
                    checkpoint["text_vocab_size"], "prompt")
    _integer(prompts, "max_length", 1, 4096)


def _inference_checkpoint(directory: Path, *, installing: bool = False) -> dict:
    raw = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or not isinstance(raw.get("model_state"), dict):
        raise ValueError("Expected a DiT checkpoint with model_state")
    if raw.get("text_input_dim", 0) != 0 or raw.get("text_encoder_name"):
        raise ValueError("PC bundles require learned prompt embeddings")
    grid = raw.get("grid_size")
    if (not isinstance(grid, (list, tuple)) or len(grid) != 3
            or any(type(side) is not int or not 1 <= side <= 256 for side in grid)):
        raise ValueError("Invalid grid_size")
    loss = raw.get("loss")
    if type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0:
        raise ValueError("Invalid loss in checkpoint")
    # Carry only inference settings, never optimizer tensors, data paths or logs.
    settings = dict(
        text_vocab_size=_integer(raw, "text_vocab_size", 2, 1_000_000),
        block_vocab_size=_integer(raw, "block_vocab_size", 2, 1_000_000),
        grid_size=tuple(grid), d_model=_integer(raw, "d_model", 2, 8192),
        nhead=_integer(raw, "nhead", 1, 256),
        num_layers=_integer(raw, "layers", 1, 256),
        dim_feedforward=_integer(raw, "dim_feedforward", 1, 65536),
        diffusion_steps=_integer(raw, "diffusion_steps", 1, 10000),
        window_size=_integer(raw, "window_size", 0, 256),
        text_input_dim=0, text_encoder_name="", ssa_normalize=raw.get("ssa_normalize", False),
    )
    if settings["d_model"] % settings["nhead"] or type(settings["ssa_normalize"]) is not bool:
        raise ValueError("Invalid attention configuration")
    for key, low, high in (("ssa_topk", 0, 65536), ("recurrent_depth", 1, 256),
                           ("moe_experts", 0, 256), ("moe_active", 0, 256)):
        if key in raw:
            settings[key] = _integer(raw, key, low, high)
    for key in ("tread_ratio", "voxel_mask_ratio"):
        if key in raw:
            if type(raw[key]) not in (int, float) or not 0 <= raw[key] <= 1:
                raise ValueError(f"Invalid {key}")
            settings[key] = raw[key]
    _check_vocabs(directory, settings)
    # Meta tensors check the real architecture without allocating a second
    # randomly initialized model or perturbing the training RNG on Kaggle.
    with torch.device("meta"):
        expected = VoxelTransformer(**settings).state_dict()
    state = raw["model_state"]
    if state.keys() != expected.keys():
        raise ValueError("Checkpoint keys do not match DiT architecture")
    for key, target in expected.items():
        tensor = state[key]
        if (type(tensor) is not torch.Tensor or tensor.device.type != "cpu"
                or tensor.layout != torch.strided or tensor.shape != target.shape
                or tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                or not torch.isfinite(tensor).all().item()):
            raise ValueError(f"Invalid or nonfinite model tensor: {key}")
    settings["layers"] = settings.pop("num_layers")
    result = dict(settings, epoch=_integer(raw, "epoch", 1, 1_000_000), loss=float(loss),
                  model_state={k: v.detach().clone() for k, v in state.items()})
    if installing and result.keys() != raw.keys():
        raise ValueError("Unexpected fields in inference checkpoint")
    return result


def _manifest(directory: Path, name: str, checkpoint: dict) -> dict:
    return dict(format=_FORMAT, name=name, epoch=checkpoint["epoch"],
                grid_size=list(checkpoint["grid_size"]), loss=checkpoint["loss"],
                sha256={k: _sha256(directory / k) for k in _FILES})


def build_bundle(run_dir: Path, destination: Path, *, name: str = "dit_pc16") -> Path:
    """Atomically publish a compact ZIP from a completed training checkpoint."""
    _validate_name(name)
    run_dir, destination = Path(run_dir), Path(destination)
    if destination.suffix.lower() != ".zip":
        raise ValueError("Bundle destination must be a .zip file")
    checkpoint = _inference_checkpoint(run_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp)
        torch.save(checkpoint, staging / "model.pt")
        for filename in _FILES[1:]:
            shutil.copyfile(run_dir / filename, staging / filename)
        manifest = _manifest(staging, name, checkpoint)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        archive = staging / "bundle.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as output:
            for filename, limit in _LIMITS.items():
                if (staging / filename).stat().st_size > limit:
                    raise ValueError(f"{filename} exceeds PC bundle limit")
                output.write(staging / filename, f"runs/{name}/{filename}")
        os.replace(archive, destination)
    return destination


def install_bundle(bundle: Path, *, runs_dir: Path | None = None, sha256: str | None = None) -> Path:
    """Verify all files before making a new run visible. Never replace a run."""
    if runs_dir is None:
        from app.paths import RUNS_DIR
        runs_dir = RUNS_DIR
    bundle, runs_dir = Path(bundle), Path(runs_dir)
    if sha256 is not None and _sha256(bundle) != sha256.lower():
        raise ValueError("Archive SHA-256 mismatch")
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
        if len(names) != len(_LIMITS) or len(names[0].split("/")) != 3:
            raise ValueError("Unexpected ZIP layout")
        name = names[0].split("/")[1]
        _validate_name(name)
        prefix = f"runs/{name}/"
        if set(names) != {prefix + f for f in _LIMITS}:
            raise ValueError("Unexpected ZIP entries")
        target = runs_dir / name
        if os.path.lexists(target):
            raise FileExistsError(f"Model already exists: {target}")
        runs_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=runs_dir) as temp:
            staging = Path(temp) / "payload"
            staging.mkdir()
            # Only write hard-coded basenames. Never extract user-provided paths.
            for filename, limit in _LIMITS.items():
                info = archive.getinfo(prefix + filename)
                if info.file_size > limit:
                    raise ValueError(f"Oversized ZIP entry: {filename}")
                with archive.open(info) as source, (staging / filename).open("wb") as out:
                    shutil.copyfileobj(source, out)
            manifest = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
            if (not isinstance(manifest, dict)
                    or manifest.get("sha256") != {k: _sha256(staging / k) for k in _FILES}):
                raise ValueError("PC bundle SHA-256 mismatch")
            checkpoint = _inference_checkpoint(staging, installing=True)
            if manifest != _manifest(staging, name, checkpoint):
                raise ValueError("Incompatible bundle manifest")
            if os.path.lexists(target):
                raise FileExistsError(f"Model already exists: {target}")
            staging.rename(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("run_dir", type=Path)
    build.add_argument("destination", type=Path)
    build.add_argument("--name", default="dit_pc16")
    install = commands.add_parser("install")
    install.add_argument("bundle", type=Path)
    install.add_argument("--runs-dir", type=Path)
    install.add_argument("--sha256")
    args = parser.parse_args()
    try:
        if args.command == "build":
            result = build_bundle(args.run_dir, args.destination, name=args.name)
            print(f"{result}  SHA-256 {_sha256(result)}")
        else:
            print(install_bundle(args.bundle, runs_dir=args.runs_dir, sha256=args.sha256))
    except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"PC bundle error: {exc}\n")


if __name__ == "__main__":
    main()
