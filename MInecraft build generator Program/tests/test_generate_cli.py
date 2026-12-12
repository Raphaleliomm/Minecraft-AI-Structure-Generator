"""Inference-only checks for portable and external-encoder DiT checkpoints."""
import json
import sys

import pytest
import torch

import generate
from dataset import AIR, PromptTokenizer, VoxelTokenizer, load_schematic
from generate import _cached_prompt, main
from model import VoxelTransformer


def _checkpoint(folder, external=False, grid=(4, 4, 4), **overrides):
    tok = PromptTokenizer(max_length=24)
    tok.fit(["stone house"])
    tok.save(folder / "prompt_vocab.json")
    VoxelTokenizer({AIR: 0, "minecraft:stone": 1, "minecraft:glass": 2}).save(folder / "block_vocab.json")
    params = dict(text_vocab_size=4, block_vocab_size=3, grid_size=grid,
                  d_model=8, nhead=2, dim_feedforward=16, window_size=2,
                  text_input_dim=6 if external else 0,
                  text_encoder_name="Phi-3.5-mini" if external else "",
                  tread_ratio=0, ssa_topk=0, voxel_mask_ratio=0, diffusion_steps=12)
    model = VoxelTransformer(num_layers=2, **params).eval()
    torch.save(dict(**params, layers=2, model_state=model.state_dict(), **overrides),
               folder / "model.pt")
    return ["stone house", "--device", "cpu", "--run-dir", str(folder), "--offline",
            "--seed", "48", "--output", str(folder / "result" / "sample.schem")]


def test_installed_pc16_is_a_fallback_only_for_16(tmp_path, monkeypatch):
    monkeypatch.setattr(generate, "default_run_dir", lambda size: tmp_path / f"voxel_transformer_{size}")
    pc = tmp_path / "dit_pc16"
    pc.mkdir()
    _checkpoint(pc, grid=(16, 16, 16))
    for flags in ([], ["--model-size", "16"]):
        main(["stone house", "--device", "cpu", "--offline", "--diffusion-steps", "1",
              "--output", str(pc / "result.schem"), *flags])
    assert generate._default_model_dir("32") == tmp_path / "voxel_transformer_32"
    legacy = tmp_path / "voxel_transformer_16"
    legacy.mkdir()
    (legacy / "model.pt").touch()
    assert generate._default_model_dir("16") == legacy


def test_cpu_cli_infers_grid_and_is_repeatable_without_transformers(tmp_path, monkeypatch):
    args = _checkpoint(tmp_path)
    monkeypatch.setitem(sys.modules, "app.transformer_encoder", None)
    generate = VoxelTransformer.generate

    def checked_generate(self, **kwargs):
        assert self.grid_size == (4, 4, 4) and self.ssa_topk == 0
        assert self.diffusion_steps == 12 and kwargs["prompt_ids"].shape == (1, 24)
        assert not self.training and not torch.is_grad_enabled()
        return generate(self, **kwargs)

    monkeypatch.setattr(VoxelTransformer, "generate", checked_generate)
    path = tmp_path / "result" / "sample.schem"
    main(args)
    result = load_schematic(path)
    assert 0 < result.num_voxels <= 64
    main(args)
    assert result == load_schematic(path)


def test_cli_rejects_mismatched_and_untrained_checkpoints(tmp_path, capsys):
    args = _checkpoint(tmp_path)
    with pytest.raises(SystemExit):
        main(args + ["--model-size", "16"])
    assert "differs from checkpoint grid" in capsys.readouterr().err
    VoxelTokenizer().save(tmp_path / "block_vocab.json")
    with pytest.raises(SystemExit):
        main(args)
    assert "Vocabulary sizes" in capsys.readouterr().err
    args = _checkpoint(tmp_path, training_from_scratch=True, epoch=0)
    with pytest.raises(SystemExit):
        main(args)
    assert "initial weights" in capsys.readouterr().err


def test_offline_external_prompt_cache_requires_exact_match(tmp_path, monkeypatch):
    args = _checkpoint(tmp_path, external=True)
    monkeypatch.setitem(sys.modules, "app.transformer_encoder", None)
    meta = dict(encoder_name="Phi-3.5-mini", layout="ragged",
                files=[{"prompt_preview": "x" * 80}, {"prompt_preview": "stone house"}])
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    hidden = torch.arange(24, dtype=torch.float16).reshape(4, 6)
    torch.save(dict(hidden_states=hidden, attention_masks=torch.ones(4),
                    lengths=torch.tensor([1, 3])), tmp_path / "data.pt")
    row, mask = _cached_prompt(tmp_path, "stone house", "Phi-3.5-mini")
    assert torch.equal(row[0], hidden[1:]) and mask.shape == (1, 3)
    with pytest.raises(ValueError, match="exact cached"):
        _cached_prompt(tmp_path, "x" * 80, "Phi-3.5-mini")
    with pytest.raises(ValueError, match="ragged prompt cache"):
        _cached_prompt(tmp_path, "stone house", "Flan-T5-small")
    main(args + ["--prompt-cache", str(tmp_path), "--diffusion-steps", "2"])
    assert load_schematic(tmp_path / "result" / "sample.schem").num_voxels > 0
