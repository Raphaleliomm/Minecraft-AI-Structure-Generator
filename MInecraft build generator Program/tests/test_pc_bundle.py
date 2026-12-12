"""Inference-only checks for the TPU-to-PC bundle. No optimizer steps."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import pytest
import torch

from app import model_manager, pc_bundle
from model import VoxelTransformer


@pytest.fixture
def run(tmp_path):
    folder = tmp_path / "source"
    folder.mkdir()
    model = VoxelTransformer(3, 2, (2, 2, 2), 8, 2, 1, 16, window_size=2, diffusion_steps=2)
    state = dict(model_state=model.state_dict(), epoch=1, loss=1.5,
                 text_vocab_size=3, block_vocab_size=2, grid_size=(2, 2, 2),
                 d_model=8, nhead=2, layers=1, dim_feedforward=16,
                 window_size=2, diffusion_steps=2, ssa_normalize=True,
                 text_encoder_name="", text_input_dim=0, optimizer_state={"m": torch.ones(8)},
                 scheduler_state={"last_epoch": 2}, data_dirs=["private path"])
    torch.save(state, folder / "model.pt")
    (folder / "block_vocab.json").write_text(json.dumps({
        "block_to_id": {"minecraft:air": 0, "minecraft:stone": 1},
        "block_entity_types": [],
    }))
    (folder / "prompt_vocab.json").write_text(json.dumps({
        "token_to_id": {"<pad>": 0, "<unk>": 1, "stone": 2}, "max_length": 8,
    }))
    return folder


def test_install_and_generate_offline(run, tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setattr(model_manager, "MODELS_DIR", runs)
    rng = torch.get_rng_state()
    archive = pc_bundle.build_bundle(run, tmp_path / "model.zip")
    assert torch.equal(rng, torch.get_rng_state())
    with zipfile.ZipFile(archive) as zf:
        assert set(zf.namelist()) == {
            "runs/dit_pc16/" + filename
            for filename in ("manifest.json", "model.pt", "prompt_vocab.json", "block_vocab.json")
        }
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(sys, "argv", ["pc_bundle", "install", str(archive),
                                    "--sha256", digest, "--runs-dir", str(runs)])
    pc_bundle.main()
    installed = runs / "dit_pc16"
    checkpoint = torch.load(installed / "model.pt", map_location="cpu", weights_only=True)
    assert not ({"optimizer_state", "scheduler_state", "data_dirs"} & checkpoint.keys())
    assert checkpoint["text_input_dim"] == 0
    entries = model_manager.ModelRegistry().discover()
    assert [entry.name for entry in entries] == ["dit_pc16"]
    model = VoxelTransformer(3, 2, (2, 2, 2), 8, 2, 1, 16, window_size=2, diffusion_steps=2)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    result = model.generate(torch.tensor([[2, 0]]), temperature=0, chunk_voxels=2)
    assert result.shape == (1, 2, 2, 2) and set(result.flatten().tolist()) <= {0, 1}
    with pytest.raises(FileExistsError):
        pc_bundle.install_bundle(archive, runs_dir=runs)
    with pytest.raises(ValueError, match="SHA-256"):
        pc_bundle.install_bundle(archive, runs_dir=runs, sha256="bad")


def test_kaggle_result_matches_best_epoch_and_export(run, tmp_path, monkeypatch):
    import kaggle_pc_result as result
    import shutil
    export = tmp_path / "export"
    source = export / "data-upload"
    source.mkdir(parents=True)
    for name in ("block_vocab.json", "prompt_vocab.json"):
        shutil.copyfile(run / name, source / name)
    (source / "data_report.json").write_text("{}")
    (export / "kernel-metadata.json").write_text('{"id":"user/pc16"}')
    monkeypatch.setattr(result, "kaggle", lambda *args: "KernelWorkerStatus.QUEUED")
    assert result.collect(export, 1, runs_dir=tmp_path / "runs") is None
    assert not (tmp_path / "runs").exists()

    def fake_kaggle(*args):
        if args[0] == "status":
            assert args[1] == "user/pc16/1"
            return "KernelWorkerStatus.COMPLETE"
        assert args[1] == "user/pc16/1"
        folder = Path(args[3])
        pc_bundle.build_bundle(run, folder / "dit_pc16.zip")
        (folder / "data_report.json").write_text("{}")
        (folder / "metrics.json").write_text(json.dumps([
            dict(epoch=1, validation_ce=1.5, saved=True),
            dict(epoch=2, validation_ce=2.0, saved=False)]))

    monkeypatch.setattr(result, "kaggle", fake_kaggle)
    path = result.collect(export, 1, runs_dir=tmp_path / "runs")
    assert (path / "model.pt").is_file()
    folder = export / "result-v1"
    (folder / "metrics.json").write_text('[{"epoch":1, "validation_ce":2, "saved":true}]')
    with pytest.raises(ValueError, match="best validation epoch"):
        result.check_result(folder, source)
    (source / "block_vocab.json").write_text("{}")
    with pytest.raises(ValueError, match="block_vocab"):
        result.check_result(folder, source)


@pytest.mark.parametrize("changes", [
    dict(epoch=0), dict(loss=float("inf")), dict(text_encoder_name="Phi-3.5-mini"),
    dict(text_input_dim=3072), dict(diffusion_steps=0), dict(layers=2), dict(grid_size=(3, 2, 2)),
    dict(model_state={}), dict(block_vocab_size=3), dict(text_vocab_size=4),
])
def test_bad_checkpoint_does_not_replace_archive(run, tmp_path, changes):
    archive = tmp_path / "model.zip"
    archive.write_bytes(b"previous")
    path = run / "model.pt"
    state = torch.load(path, weights_only=True)
    state.update(changes)
    torch.save(state, path)
    with pytest.raises(ValueError):
        pc_bundle.build_bundle(run, archive)
    assert archive.read_bytes() == b"previous"


def test_nonfinite_weights_rejected(run, tmp_path):
    path = run / "model.pt"
    state = torch.load(path, weights_only=True)
    state["model_state"]["text_embedding.weight"][0, 0] = float("nan")
    torch.save(state, path)
    with pytest.raises(ValueError, match="nonfinite"):
        pc_bundle.build_bundle(run, tmp_path / "model.zip")


@pytest.mark.parametrize("filename,mapping,token", [
    ("block_vocab.json", "block_to_id", "minecraft:air"),
    ("prompt_vocab.json", "token_to_id", "<pad>"),
])
def test_invalid_token_ids_rejected(run, tmp_path, filename, mapping, token):
    path = run / filename
    vocabulary = json.loads(path.read_text())
    vocabulary[mapping][token] = 1
    path.write_text(json.dumps(vocabulary))
    with pytest.raises(ValueError, match="vocabulary"):
        pc_bundle.build_bundle(run, tmp_path / "model.zip")


@pytest.mark.parametrize("name", ["..", "CON", "C:bad", "nested/folder", r"..\x", "trailing."])
def test_reject_unsafe_paths_on_install(tmp_path, name):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for filename in ("manifest.json", "model.pt", "prompt_vocab.json", "block_vocab.json"):
            archive.writestr(f"runs/{name}/{filename}", b"")
    with pytest.raises(ValueError):
        pc_bundle.install_bundle(path, runs_dir=tmp_path / "runs")
    assert list(tmp_path.iterdir()) == [path]


def test_tampering_detected_before_model_loading(run, tmp_path, monkeypatch):
    original = pc_bundle.build_bundle(run, tmp_path / "original.zip", name="custom")
    modified = tmp_path / "modified.zip"
    with zipfile.ZipFile(original) as source, zipfile.ZipFile(modified, "w") as out:
        for name in source.namelist():
            contents = source.read(name)
            out.writestr(name, contents + b"x" if name.endswith("model.pt") else contents)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unexpected model load"))
    runs = tmp_path / "runs"
    with pytest.raises(ValueError, match="SHA-256"):
        pc_bundle.install_bundle(modified, runs_dir=runs)
    assert not list(runs.iterdir())
