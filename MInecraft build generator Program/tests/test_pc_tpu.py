"""Offline export and forward-only tests. No optimizer or TPU runtime required."""
import json
from pathlib import Path
import sys
from types import ModuleType

import pytest
import torch

from app import pc_tpu
from dataset import PromptTokenizer, VoxelTokenizer
from kaggle_tpu_export import export_pc, PC_SOURCE


@pytest.fixture
def prepared(tmp_path):
    folder = tmp_path / "prepared"
    folder.mkdir()
    report = dict(train_examples=17, validation_examples=3, text_vocab_size=4, block_vocab_size=2)
    (folder / "data_report.json").write_text(json.dumps(report))
    VoxelTokenizer({"minecraft:air": 0, "minecraft:stone": 1}).save(folder / "block_vocab.json")
    prompts = PromptTokenizer(max_length=24)
    prompts.fit(["stone", "brick"])
    prompts.save(folder / "prompt_vocab.json")
    rows = torch.arange(20)
    torch.save(dict(voxels=(rows[:, None] == torch.arange(4096)).short(),
                    prompts=torch.stack([prompts.encode("stone")] * 20).int(),
                    validation=rows >= 17, sample_weight=torch.ones(20)), folder / "pc_data.pt")
    return folder


def test_notebook_pins_sources_and_data(prepared, tmp_path):
    folder = export_pc(tmp_path / "export", prepared, "user/pc16-test", "user/data", epochs=4)
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    assert meta["is_private"] == meta["enable_tpu"] == "true"
    assert meta["enable_gpu"] == "false" and meta["machine_shape"] == "TpuV5E8"
    assert meta["dataset_sources"] == ["user/data"]
    assert pc_tpu.fingerprints(prepared) == pc_tpu.fingerprints(folder / "data-upload")
    cells = json.loads((folder / meta["code_file"]).read_text())["cells"]
    code = ["".join(cell["source"]) for cell in cells]
    assert 'xm.xla_device_hw(device) != "TPU"' in code[0]
    assert "epochs=4" in code[-1] and all(h in code[-1] for h in pc_tpu.fingerprints(prepared).values())
    src = tmp_path / "src"
    (src / "app").mkdir(parents=True)
    for cell in code[1:-1]:
        exec(cell, {"src": src})
    for path in PC_SOURCE:
        assert (src / path).read_text(encoding="utf-8") == (
            Path(__file__).resolve().parents[1] / path).read_text(encoding="utf-8")
    (folder / "data-upload" / "secret.txt").touch()
    with pytest.raises(ValueError, match="Unexpected files"):
        export_pc(folder, prepared, "user/test", "user/data")


def test_splits_padding_masks_and_forward(prepared):
    data, report = pc_tpu.load_prepared(prepared)
    first, last = list(pc_tpu.batches(data, False, 1))
    assert first[0].shape == last[0].shape == (16, 4096)
    assert last[2][0].any() and not last[2][1:].any()
    assert set(first[0].argmax(1).tolist() + last[0][:1].argmax(1).tolist()) == set(range(17))
    val = next(pc_tpu.batches(data, True, 1))
    assert set(val[0][:3].argmax(1).tolist()) == {17, 18, 19}
    assert not val[2][3:].any()
    assert torch.equal(val[2], next(pc_tpu.batches(data, True, 2))[2])
    model, config = pc_tpu.make_model(report)
    assert config["text_input_dim"] == config["ssa_topk"] == config["tread_ratio"] == 0
    with torch.inference_mode():
        ce, logits = pc_tpu.predict(model.eval(), *(arg[:1] for arg in val[:4]))
        assert torch.isfinite(ce).all() and logits.shape == (1, 4096, 2)


def test_refuse_all_padding_and_bad_split(prepared):
    assert PromptTokenizer().encode("!!").tolist()[0] == 1
    data = torch.load(prepared / "pc_data.pt", weights_only=True)
    data["prompts"][0].zero_()
    torch.save(data, prepared / "pc_data.pt")
    with pytest.raises(ValueError, match="prompts"):
        pc_tpu.load_prepared(prepared)
    data["validation"].zero_()
    torch.save(data, prepared / "pc_data.pt")
    with pytest.raises(ValueError, match="split"):
        pc_tpu.load_prepared(prepared)


@pytest.mark.parametrize("device,hardware", [("cpu", "CPU"), ("cuda", "GPU"), ("xla", "CPU")])
def test_abort_before_training_when_no_tpu(monkeypatch, tmp_path, device, hardware):
    xla = ModuleType("torch_xla")
    xla.core = ModuleType("torch_xla.core")
    xm = xla.core.xla_model = ModuleType("torch_xla.core.xla_model")
    xm.xla_device = lambda: torch.device(device)
    xm.xla_device_hw = lambda _: hardware
    for module in (xla, xla.core, xm):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(RuntimeError, match="assigned TPU"):
        pc_tpu.run(tmp_path, expected={})
