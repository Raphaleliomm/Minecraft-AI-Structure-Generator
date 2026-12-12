import json

import numpy as np
import pytest
import torch

from app.pc_prepare import _palette, prepare
from dataset import AIR, PromptTokenizer, VoxelTokenizer, save_schem


def _write(root, name, grid, prompt, block="minecraft:stone"):
    root.mkdir(exist_ok=True, parents=True)
    save_schem(root / f"{name}.schem", grid, [AIR, block])
    (root / f"{name}.txt").write_text(prompt, encoding="utf-8")


def test_pc_data_split_dedup_weights_and_train_only_vocab(tmp_path):
    root = tmp_path / "source"
    output = tmp_path / "pack"
    # Each shape, block and prompt identifies one structure.
    for i in range(20):
        grid = torch.ones((5, 5, 2), dtype=torch.long)
        grid.view(-1)[:i] = 0
        _write(root, str(i), grid, f"build test{i}", f"minecraft:test{i}")
    cube = torch.ones((5, 5, 2), dtype=torch.long)
    _write(root, "copy", cube, "build test0---alternate test0", "minecraft:test0")
    _write(root / "PhantomMarket", "excluded", cube, "excluded", "minecraft:diamond_block")
    _write(root / "in progress", "unfinished", cube, "unfinished", "minecraft:diamond_block")
    _write(root, "too_big", torch.ones((17, 1, 2), dtype=torch.long), "huge")
    _write(root, "tiny", torch.ones((2, 1, 1), dtype=torch.long), "tiny")
    _write(root, "air", torch.zeros_like(cube), "empty")
    _write(root, "empty_text", cube, ":::")
    _write(root, "unsupported", cube, "legacy", "legacy:1")
    (root / "broken.schem").write_bytes(b"broken")
    (root / "broken.txt").write_text("broken")
    report = prepare([root], output)
    assert str(tmp_path) not in json.dumps(report)
    assert json.loads((output / "data_report.json").read_text()) == report
    assert report["train_structures"] == 19
    assert report["validation_structures"] == 1
    assert report["oversized_or_unreadable_files"] == 2
    for reason in ("tiny_files", "empty_files", "empty_prompts", "unsupported_block_files",
                   "duplicate_files", "duplicate_prompts"):
        assert report["filtered"][reason] == 1
    data = torch.load(output / "pc_data.pt", weights_only=True)
    voxels, prompts, validation = data["voxels"], data["prompts"], data["validation"]
    assert voxels.dtype == torch.int16 and voxels.shape == (21, 4096)
    assert prompts.dtype == torch.int32 and prompts.shape == (21, 24)
    assert validation.dtype == torch.bool and validation.shape == (21,)
    assert not {bytes(x.numpy()) for x in voxels[validation]} & {
        bytes(x.numpy()) for x in voxels[~validation]}
    assert torch.all((prompts[validation] == 1).any(dim=1))
    assert not (prompts[~validation] == 1).any()
    vocab = VoxelTokenizer.load(output / "block_vocab.json")
    tokenizer = PromptTokenizer.load(output / "prompt_vocab.json")
    assert tokenizer.max_length == 24 and vocab.vocab_size == 20
    for i in range(20):
        assert (f"test{i}" in tokenizer.token_to_id) == (f"minecraft:test{i}" in vocab.block_to_id)
    assert not set(tokenizer.token_to_id) & {"huge", "broken", "excluded", "tiny", "unfinished"}
    for mask in (validation, ~validation):
        weights = data["sample_weight"][mask]
        assert weights.mean().item() == pytest.approx(1)
        _, inverse = torch.unique(voxels[mask], dim=0, return_inverse=True)
        totals = torch.bincount(inverse, weights=weights)
        torch.testing.assert_close(totals, totals.mean().expand_as(totals))
    full = voxels[(voxels != 0).sum(dim=1) == 50][0].reshape(16, 16, 16)
    assert (full[5:10, :5, 7:9] != 0).all()


def test_rare_variant_reuses_same_material_before_stone():
    names = [AIR, "minecraft:stone", "minecraft:oak_log[axis=y]",
             "minecraft:oak_log[axis=z]", "minecraft:iron_block"]
    blocks, lookup, kind, fallback = _palette(names, np.array([456, 25, 30, 2, 0]), 3)
    assert blocks.id_to_block == [AIR, names[2], names[1]]
    assert lookup.tolist() == [0, 2, 1, 1, 2]
    assert kind.tolist() == [0, 0, 0, 1, 2]
    assert fallback == "minecraft:stone"


def test_pc_prepare_refuses_empty_holdout(tmp_path):
    grid = torch.ones((4, 4, 4), dtype=torch.long)
    _write(tmp_path, "same", grid, "house")
    _write(tmp_path, "again", grid, "castle")
    with pytest.raises(ValueError, match="two distinct"):
        prepare([tmp_path], tmp_path / "out")
