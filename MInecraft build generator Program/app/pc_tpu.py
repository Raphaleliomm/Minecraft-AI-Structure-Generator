"""Train the standalone 16³ DiT on pre-encoded examples. TPU only."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import torch
from torch.nn import functional as F

from app.pc_bundle import build_bundle
from model import VoxelTransformer


SEED = 42
STEPS = 12
BATCH = 16
DATA_FILES = ("pc_data.pt", "block_vocab.json", "prompt_vocab.json", "data_report.json")


def fingerprints(root):
    return {name: hashlib.sha256((Path(root) / name).read_bytes()).hexdigest()
            for name in DATA_FILES}


def load_prepared(root):
    root = Path(root)
    report = json.loads((root / "data_report.json").read_text(encoding="utf-8"))
    data = torch.load(root / "pc_data.pt", weights_only=True, map_location="cpu")
    train_count, val_count = report["train_examples"], report["validation_examples"]
    count = train_count + val_count
    val, weight = data["validation"], data["sample_weight"]
    if (train_count < BATCH or val_count < 1 or val.dtype != torch.bool or
            val.shape != (count,) or int(val.sum()) != val_count or weight.shape != (count,)
            or not torch.isfinite(weight).all() or not (weight > 0).all()):
        raise ValueError("Invalid train/validation split or sample weights")
    for field, width, size, filename, key in (
        ("voxels", 4096, report["block_vocab_size"], "block_vocab.json", "block_to_id"),
        ("prompts", 24, report["text_vocab_size"], "prompt_vocab.json", "token_to_id"),
    ):
        vocab = json.loads((root / filename).read_text(encoding="utf-8"))
        ids = data[field]
        if (len(vocab[key]) != size or set(vocab[key].values()) != set(range(size))
                or ids.shape != (count, width) or ids.dtype not in (torch.int16, torch.int32, torch.int64)
                or ids.min() < 0 or ids.max() >= size or not ids.ne(0).any(dim=1).all()):
            raise ValueError(f"Bad {field} or vocabulary")
        data[field] = ids.long()
    return data, report


def make_model(report):
    config = dict(text_vocab_size=report["text_vocab_size"], block_vocab_size=report["block_vocab_size"],
                  grid_size=(16, 16, 16), d_model=128, nhead=4, num_layers=4,
                  dim_feedforward=384, dropout=0.05, recurrent_depth=1, window_size=4,
                  diffusion_steps=STEPS, text_encoder_name="", text_input_dim=0,
                  ssa_topk=0, ssa_normalize=True, tread_ratio=0., voxel_mask_ratio=0.)
    model = VoxelTransformer(**config)
    # Start nearby voxels with related positional codes. The result remains
    # a normal trainable position_embedding and needs no custom PC loader.
    axis = torch.linspace(-1., 1., 16)
    x, y, z = torch.meshgrid(axis, axis, axis, indexing="ij")
    coords = torch.stack([x, y, z, torch.maximum(x.abs(), z.abs())], dim=-1).reshape(4096, 4)
    phases = coords[:, :, None] * torch.arange(1, 17) * (math.pi / 4)
    with torch.no_grad():
        model.position_embedding.weight.mul_(.1).add_(
            torch.cat([phases.sin(), phases.cos()], dim=2).reshape(4096, 128))
    config["layers"] = config.pop("num_layers")
    return model, config


def batches(data, validation, epoch):
    """Fixed shapes, per-epoch shuffle, identical validation masks each epoch."""
    rng = torch.Generator().manual_seed(SEED + (0 if validation else epoch))
    indices = torch.where(data["validation"] == validation)[0]
    indices = indices[torch.randperm(len(indices), generator=rng)]
    for start in range(0, len(indices), BATCH):
        ids = indices[start:start+BATCH]
        # Padding has zero contribution to both loss and all reported metrics.
        valid = len(ids)
        if valid < BATCH:
            ids = F.pad(ids, (0, BATCH-valid), value=int(ids[0]))
        target = data["voxels"][ids]
        prompts = data["prompts"][ids]
        t = torch.randint(1, STEPS+1, (BATCH,), generator=rng).float() / STEPS
        if validation:
            t[::2] = 1.0
            t[1::2] = .5
        masked = torch.rand(target.shape, generator=rng) < t[:, None]
        masked[valid:] = False
        yield target, prompts, masked, t, data["sample_weight"][ids].float()


def predict(model, target, prompts, masked, t):
    noisy = target.masked_fill(masked, model.start_token_id)
    logits = model(prompt_ids=prompts, noisy_ids=noisy, diffusion_time=t)
    ce = F.cross_entropy(logits.flatten(0, 1).float(), target.flatten(), reduction="none")
    return ce.view_as(target), logits


@torch.no_grad()
def validate(model, data, device, xm):
    """Compare matched and shuffled prompts, including generation from all masks."""
    model.eval()
    totals = torch.zeros(8, dtype=torch.float64)
    for batch in batches(data, True, 0):
        target, prompts, masked, t, _ = [v.to(device) for v in batch]
        ce, logits = predict(model, target, prompts, masked, t)
        shuffled = prompts.roll(-1, 0)
        wrong, _ = predict(model, target, shuffled, masked, t)
        predicted = logits.argmax(-1)
        solid = (target != 0) & masked
        occupied = (predicted != 0) & masked
        changed = (prompts != shuffled).any(1) & (target != target.roll(-1, 0)).any(1)
        fully = masked & ((t == 1) & changed)[:, None]
        row = torch.stack([(ce * masked).sum(), masked.sum().float(),
                           (solid & occupied).sum().float(), (solid | occupied).sum().float(),
                           ((target == predicted) & solid).sum().float(), solid.sum().float(),
                           ((wrong - ce) * fully).sum(), fully.sum().float()])
        xm.mark_step()
        totals += row.cpu().double()
    a, n, overlap, union, exact, blocks, delta, full = totals.tolist()
    if not torch.isfinite(totals).all() or not n or not blocks:
        raise FloatingPointError("Invalid validation results")
    return dict(validation_ce=a/n, occupancy_iou=overlap/max(1, union),
                solid_id_accuracy=exact/blocks, prompt_comparisons=int(full / 4096),
                shuffled_minus_matched_ce=delta/full if full else None)


def run(root, *, expected, epochs=16, output="/kaggle/working", max_minutes=120):
    import torch_xla.core.xla_model as xm
    device = xm.xla_device()
    if device.type != "xla" or xm.xla_device_hw(device) != "TPU":
        raise RuntimeError("Training requires an assigned TPU")
    started = time.monotonic()
    root, output = Path(root), Path(output)
    if fingerprints(root) != expected:
        raise ValueError("Dataset changed since notebook creation. Re-export the notebook.")
    data, report = load_prepared(root)
    output.mkdir(parents=True, exist_ok=True)
    for name in DATA_FILES[1:]:
        shutil.copyfile(root / name, output / name)
    torch.manual_seed(SEED)
    xm.set_rng_state(SEED, device)
    model, config = make_model(report)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00055, weight_decay=.01, foreach=False)
    steps = math.ceil(report["train_examples"] / BATCH)
    print(json.dumps(dict(hardware=xm.xla_device_hw(device), parameters=model.num_parameters,
                          from_scratch=True, train=report["train_examples"],
                          validation=report["validation_examples"], epochs=epochs, steps=steps,
                          batch=BATCH, lr=optimizer.param_groups[0]["lr"], **config)), flush=True)
    best = math.inf
    history = []
    for epoch in range(1, epochs+1):
        model.train()
        running = 0.
        for step, batch in enumerate(batches(data, False, epoch), 1):
            target, prompts, masked, t, weights = [v.to(device) for v in batch]
            optimizer.zero_grad(set_to_none=True)
            ce, _ = predict(model, target, prompts, masked, t)
            # Equalize examples across timesteps and compensate for duplicate captions.
            w = masked.float() * weights[:, None] / masked.sum(1, keepdim=True).clamp_min(1)
            w = w * torch.where(target == 0, 1., 2.)
            loss = (ce * w).sum() / w.sum().clamp_min(1.)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=False)
            check = torch.stack([loss.detach(), norm.detach()])
            xm.mark_step()
            value, before_clip = check.cpu().tolist()
            if not math.isfinite(value) or not math.isfinite(before_clip):
                raise FloatingPointError(f"Nonfinite loss or gradient BEFORE update {epoch}/{step}")
            xm.optimizer_step(optimizer, barrier=True)
            running += value
            elapsed = time.monotonic() - started
            if step == 1 or step % 50 == 0 or step == steps:
                print(f"epoch={epoch}/{epochs} step={step}/{steps} loss={running/step:.5f} "
                      f"grad_norm={before_clip:.4f} elapsed={elapsed:.1f}s", flush=True)
            if history and elapsed > max_minutes*60:
                print("Time limit reached. Keeping best validated epoch.", flush=True)
                return history
        metrics = validate(model, data, device, xm)
        improved = metrics["validation_ce"] < best
        if improved:
            best = metrics["validation_ce"]
            state = dict(config, model_state=model.state_dict(), epoch=epoch, loss=best)
            xm.save(state, str(output / "model.tmp"))
            os.replace(output / "model.tmp", output / "model.pt")
            build_bundle(output, output / "dit_pc16.zip")
        result = dict(epoch=epoch, train_loss=running/steps, **metrics, saved=improved,
                      elapsed_s=round(time.monotonic()-started, 1))
        history.append(result)
        (output / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)
    return history
