"""Prepare CPU-readable, fixed-size training data for the small TPU DiT.

Run from the program directory with
`python -m app.pc_prepare --data-dir DIR [--data-dir DIR ...] --output DIR`.
No model is loaded or trained during preparation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import torch

from dataset import (
    AIR, MultiSourceSchematicDataset, PromptTokenizer, VoxelTokenizer,
    discover_examples_many, read_schematic_size, strip_block_state,
)


GRID = (16, 16, 16)
PROMPT_LENGTH = 24
MIN_BLOCKS = 16
MAX_PALETTE = 1024
MAX_VOXELS = 400_000
HOLDOUT = 0.05


def _fits_source(path: Path) -> bool:
    """Fast rejection of large Sponge schematics before decoding NBT entities.

    Most files store the three named TAG_Shorts before the voxel payload.
    Defer ambiguous headers (nested/repeated tags or other types) to nbtlib.
    The dataset subsequently decodes and checks every accepted structure.
    """
    try:
        with gzip.open(path, "rb") as stream:
            prefix = stream.read(16384)
        for field in (b"Width", b"Height", b"Length"):
            marker = b"\x02\x00" + bytes([len(field)]) + field
            if prefix.count(marker) == 1:
                pos = prefix.index(marker) + len(marker)
                if pos + 2 <= len(prefix) and int.from_bytes(prefix[pos:pos + 2], "big") > GRID[0]:
                    return False
        size = read_schematic_size(path)
        return min(size) > 0 and max(size) <= GRID[0]
    except Exception:
        # A corrupt file must not discard the entire source.
        return False


def _excluded(path: Path) -> bool:
    return any("phantommarket" in re.sub("[^a-z0-9]", "", part.lower())
               or part.casefold() == "in progress" for part in path.resolve().parts)


def _canonical(block: str) -> str:
    # Sorting properties makes differently serialized copies of one state identical.
    if block in {"minecraft:cave_air", "minecraft:void_air"}:
        return AIR
    base, _, states = block.partition("[")
    if not states:
        return base
    return f"{base}[{','.join(sorted(states.rstrip(']').split(',')))}]"


def _collect(dataset, report: dict):
    names = [_canonical(name) for name in dataset.voxel_tokenizer.id_to_block]
    unique = [AIR] + sorted(set(names) - {AIR})
    ids = {name: index for index, name in enumerate(unique)}
    remap = np.asarray([ids[name] for name in names], dtype=np.int32)
    invalid = np.asarray([not re.fullmatch(r"minecraft:[a-z0-9_]+(?:\[[a-z0-9_=,]+\])?", name)
                          for name in unique])
    by_file = defaultdict(set)
    filtered = Counter()
    sources = Counter()
    for i, example in enumerate(dataset.examples):
        if _excluded(example.path):
            filtered["excluded_source_prompts"] += 1
            continue
        words = PromptTokenizer.split(example.prompt)[:PROMPT_LENGTH]
        if not any(re.search("[a-z0-9]", token) for token in words):
            filtered["empty_prompts"] += 1
            continue
        by_file[example.schematic_index].add((" ".join(words), i))

    grids, prompts = {}, defaultdict(set)
    for entries in by_file.values():
        _, index = min(entries)
        try:
            grid = remap[dataset[index]["voxel_ids"].numpy().reshape(-1)]
        except (OSError, ValueError, IndexError, KeyError):
            filtered["unreadable_files"] += 1
            continue
        if invalid[grid].any():
            # MCEdit's legacy:0 is not a valid Sponge block, even for empty space.
            filtered["unsupported_block_files"] += 1
            continue
        occupied = np.count_nonzero(grid)
        if occupied < MIN_BLOCKS:
            filtered["tiny_files" if occupied else "empty_files"] += 1
            continue
        sources[dataset.examples[index].source_dir.name] += 1
        key = sha256(grid.astype("<i4", copy=False).tobytes()).digest()
        if key in grids:
            filtered["duplicate_files"] += 1
        grids[key] = grid
        before = len(prompts[key])
        prompts[key].update(prompt for prompt, _ in entries)
        filtered["duplicate_prompts"] += len(entries) + before - len(prompts[key])

    report.update(sources=dict(sorted(sources.items())), filtered=dict(filtered),
                  dataset_skipped_prompts=len(dataset.skipped_examples),
                  dataset_accepted_prompts=len(dataset), unique_grids=len(grids))
    return unique, grids, prompts


def _palette(names: list[str], frequencies: np.ndarray, limit: int):
    """Rank states using each training grid once, independent of prompt count."""
    ranked = sorted((i for i in np.flatnonzero(frequencies) if i),
                    key=lambda i: (-int(frequencies[i]), names[i]))
    most_used = [names[i] for i in ranked[:limit - 1]]
    vocab = VoxelTokenizer({block: i for i, block in enumerate([AIR, *most_used])})
    fallback = vocab.block_to_id.get("minecraft:stone", 1)
    typical = {}
    for block in most_used:
        typical.setdefault(strip_block_state(block), vocab.block_to_id[block])
    mapping = np.zeros(len(names), dtype=np.int16)
    kind = np.zeros(len(names), dtype=np.uint8)
    for i, name in enumerate(names):
        if name in vocab.block_to_id:
            mapping[i] = vocab.block_to_id[name]
        elif strip_block_state(name) in typical:
            mapping[i] = typical[strip_block_state(name)]
            kind[i] = 1
        else:
            mapping[i] = fallback
            kind[i] = 2
    return vocab, mapping, kind, vocab.id_to_block[fallback]


def prepare_dataset(dataset, output: Path, *, max_palette: int = MAX_PALETTE,
                    prefilter: dict | None = None) -> dict:
    if not 2 <= max_palette <= MAX_PALETTE or tuple(dataset.target_size) != GRID:
        raise ValueError("PC data requires a 16³ grid and 2–1024 palette entries")
    report = dict(prefilter or {}, grid_size=list(GRID), prompt_max_length=PROMPT_LENGTH,
                  min_non_air_blocks=MIN_BLOCKS, max_palette=max_palette,
                  split="first 5% of sorted SHA-256 grid digests, before palette reduction")
    names, grids, prompts = _collect(dataset, report)
    ordered = sorted(grids)
    if len(ordered) < 2:
        raise ValueError("At least two distinct valid grids are required")
    cut = max(1, round(HOLDOUT * len(ordered)))
    train, validation = ordered[cut:], ordered[:cut]
    frequencies = np.zeros(len(names), dtype=np.int64)
    for key in train:
        frequencies += np.bincount(grids[key], minlength=len(names))
    blocks, lookup, kind, fallback = _palette(names, frequencies, max_palette)
    tokenizer = PromptTokenizer(max_length=PROMPT_LENGTH)
    tokenizer.fit(prompt for key in train for prompt in prompts[key])
    report.update(text_vocab_size=len(tokenizer.token_to_id), block_vocab_size=blocks.vocab_size,
                  original_train_block_states=int(np.count_nonzero(frequencies)),
                  fallback_block=fallback)

    # Two distinct structures can coincide after material replacement. Never
    # move held-out prompts into training when this happens.
    rows = []
    train_keys = set()
    for split, keys in (("train", train), ("validation", validation)):
        grouped = defaultdict(set)
        replacements = np.zeros(3, dtype=np.int64)
        for key in keys:
            grid = grids[key]
            packed = lookup[grid].tobytes()
            if packed in train_keys:
                report["validation_collisions"] = report.get("validation_collisions", 0) + 1
                continue
            replacements += np.bincount(kind[grid], minlength=3)
            grouped[packed].update(tuple(tokenizer.encode(text).tolist()) for text in prompts[key])
        if not grouped:
            raise ValueError(f"No distinct {split} grids remain after palette reduction")
        if split == "train":
            train_keys = set(grouped)
        count = sum(map(len, grouped.values()))
        report[split + "_structures"] = len(grouped)
        report[split + "_examples"] = count
        report[split + "_same_material_replacements"] = int(replacements[1])
        report[split + "_fallback_replacements"] = int(replacements[2])
        for packed, texts in grouped.items():
            weight = count / (len(grouped) * len(texts))
            voxels = np.frombuffer(packed, dtype=np.int16)
            rows.extend((voxels, text, split == "validation", weight) for text in sorted(texts))

    voxels, texts, val, weights = zip(*rows)
    tensors = dict(voxels=torch.from_numpy(np.stack(voxels)),
                   prompts=torch.tensor(texts, dtype=torch.int32),
                   validation=torch.tensor(val, dtype=torch.bool),
                   sample_weight=torch.tensor(weights, dtype=torch.float32))
    output.mkdir(parents=True, exist_ok=True)
    blocks.save(output / "block_vocab.json")
    tokenizer.save(output / "prompt_vocab.json")
    torch.save(tensors, output / "pc_data.pt")
    (output / "data_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def prepare(data_dirs, output: Path) -> dict:
    roots = sorted({Path(root).resolve() for root in data_dirs if not _excluded(Path(root))})
    if not roots or any(not root.is_dir() for root in roots):
        raise ValueError("Supply existing data directories outside PhantomMarket and 'in progress'")
    examples = [row for row in discover_examples_many(roots) if not _excluded(row[0])]
    files = sorted({row[0] for row in examples})
    print(f"Checking dimensions of {len(files)} structures...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        eligible = {path for path, fits in zip(files, pool.map(_fits_source, files)) if fits}
    print(f"Loading {len(eligible)} structures up to 16³...", flush=True)
    dataset = MultiSourceSchematicDataset(
        roots, target_size=GRID, max_voxels=MAX_VOXELS, augmentation_diversity=0,
        allow_vertical_movement=False, encoded_cache_size=4,
        raw_examples=[row for row in examples if row[0] in eligible],
        progress_callback=lambda n, total: print(f"Preparing {n}/{total}", flush=True)
        if n % 500 == 0 or n == total else None,
    )
    return prepare_dataset(dataset, output, prefilter=dict(
        max_source_side=GRID[0], source_files=len(files), source_prompts=len(examples),
        oversized_or_unreadable_files=len(files) - len(eligible)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.data_dir, args.output), indent=2))
