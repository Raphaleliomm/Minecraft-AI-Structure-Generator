"""Build a Kaggle TPU notebook and its matching source/checkpoint dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import zipfile


PC_SOURCE = ("model.py", "app/__init__.py", "app/pc_bundle.py", "app/pc_tpu.py")


def _title(ref):
    special = {"dit": "DiT", "tpu": "TPU", "pc16": "PC16"}
    return " ".join(special.get(word, word.title()) for word in ref.split("/")[-1].split("-"))


def export_pc(output: Path, prepared: Path, kernel_id: str, data_id: str, epochs=16):
    """Keep the exact trainer in the notebook and pin the four input files by hash."""
    from app.pc_tpu import DATA_FILES, fingerprints, load_prepared

    if epochs < 1:
        raise ValueError("Positive --epochs required")
    _, report = load_prepared(prepared)
    root = Path(__file__).resolve().parent
    upload = output / "data-upload"
    upload.mkdir(parents=True, exist_ok=True)
    if {p.name for p in upload.iterdir()} - {*DATA_FILES, "dataset-metadata.json"}:
        raise ValueError("Unexpected files in data-upload. Use a fresh export directory.")
    for name in DATA_FILES:
        shutil.copyfile(prepared / name, upload / name)
    (upload / "dataset-metadata.json").write_text(json.dumps(dict(
        id=data_id, title=_title(data_id), licenses=[dict(name="other")]), indent=2), encoding="utf-8")
    hashes = fingerprints(upload)
    notebook = dict(cells=[], metadata=dict(kernelspec=dict(
        display_name="Python 3", language="python", name="python3")), nbformat=4, nbformat_minor=5)

    def cell(source):
        i = len(notebook["cells"])
        compile(source, f"cell-{i}", "exec")
        notebook["cells"].append(dict(cell_type="code", id=f"pc-{i}", execution_count=None,
                                       metadata={}, outputs=[], source=source.splitlines(keepends=True)))

    cell('''import importlib.util, os, subprocess, sys, tempfile
from pathlib import Path
os.environ["PJRT_DEVICE"] = "TPU"
os.environ.setdefault("TPU_PROCESS_ADDRESSES", "local")
import torch
if importlib.util.find_spec("torch_xla") is None:
    version = torch.__version__.split("+")[0]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", f"torch_xla[tpu]=={version}"])
import torch_xla.core.xla_model as xm
device = xm.xla_device()
if device.type != "xla" or xm.xla_device_hw(device) != "TPU":
    raise RuntimeError("TPU required. No CPU/GPU training fallback.")
print("Device:", device, "hardware:", xm.xla_device_hw(device), "torch:", torch.__version__, flush=True)
src = Path(tempfile.mkdtemp(prefix="pc16-"))
(src / "app").mkdir()
sys.path.insert(0, str(src))
''')
    for name in PC_SOURCE:
        source = (root / name).read_text(encoding="utf-8")
        compile(source, name, "exec")
        # Keep the Python source readable in the notebook and avoid stale Kaggle source datasets.
        if "'''" in source:
            cell(f"(src / {name!r}).write_text({source!r}, encoding='utf-8')\n")
        else:
            cell(f"(src / {name!r}).write_text(r'''{source}''', encoding='utf-8')\n")
    cell(f'''from app.pc_tpu import run
matches = list(Path("/kaggle/input").rglob("pc_data.pt"))
if len(matches) != 1:
    raise RuntimeError(f"Expected one PC16 dataset, found {{matches}}")
history = run(matches[0].parent, expected={hashes!r}, epochs={epochs})
print("Best validation epoch:", min(history, key=lambda row: row["validation_ce"]), flush=True)
''')
    (output / "train.ipynb").write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    metadata = dict(id=kernel_id, title=_title(kernel_id), code_file="train.ipynb",
                    language="python", kernel_type="notebook", is_private="true",
                    enable_gpu="false", enable_tpu="true", enable_internet="true",
                    machine_shape="TpuV5E8", dataset_sources=[data_id], competition_sources=[],
                    kernel_sources=[], model_sources=[])
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"PC16 from scratch: {report['train_examples']} train, "
          f"{report['validation_examples']} validation, {epochs} epochs")
    return output


def export(output: Path, checkpoint: Path | None, source_id: str, kernel_id: str,
           data_id: str, epochs=160, layers=14, from_scratch=True):
    root = Path(__file__).resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    upload = output / "source-upload"
    upload.mkdir(exist_ok=True)
    if not from_scratch:
        if checkpoint is None:
            raise ValueError("A checkpoint directory is required for resume")
        for name in ("model.pt", "block_vocab.json", "prompt_vocab.json"):
            if not (checkpoint / name).is_file():
                raise FileNotFoundError(checkpoint / name)
    with zipfile.ZipFile(upload / "tpu-source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("train.py", "model.py", "dataset.py", "requirements.txt"):
            archive.write(root / name, name)
        for path in sorted((root / "app").glob("*.py")):
            archive.write(path, "app/" + path.name)
        if not from_scratch:
            for name in ("model.pt", "block_vocab.json", "prompt_vocab.json"):
                archive.write(checkpoint / name, "resume/" + name)
    (upload / "dataset-metadata.json").write_text(json.dumps(dict(
        title=_title(source_id), id=source_id,
        licenses=[dict(name="other")]), indent=2), encoding="utf-8")
    bootstrap = '''import os, sys, subprocess, importlib.util
os.environ['PJRT_DEVICE'] = 'TPU'
for module, package in (('nbtlib', 'nbtlib>=1.12.0'), ('transformers', 'transformers>=4.30.0')):
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', package])
import torch
if importlib.util.find_spec('torch_xla') is None:
    version = torch.__version__.split('+')[0]
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', f'torch_xla[tpu]=={version}'])
import torch_xla.core.xla_model as xm
device = xm.xla_device()
if xm.xla_device_hw(device) != 'TPU':
    raise RuntimeError('A TPU was requested but not assigned')
print('Device:', device, 'hardware:', xm.xla_device_hw(device), 'torch:', torch.__version__, flush=True)
'''
    slug = source_id.split("/")[-1]
    launch = f'''from pathlib import Path
roots = [p.parent.parent for p in Path('/kaggle/input').rglob('dit_tpu_training.py')
         if {slug!r} in p.parts]
if len(roots) != 1:
    raise RuntimeError(f'Expected one source folder, found: {{roots}}')
sys.path.insert(0, str(roots[0]))
from app.dit_tpu_training import run
run(roots[0], epochs={int(epochs)}, layers={int(layers)}, from_scratch={bool(from_scratch)!r})
'''
    cells = []
    for index, code in enumerate((bootstrap, launch)):
        compile(code, f"cell-{index}", "exec")
        cells.append(dict(cell_type="code", id=f"tpu-{index}", execution_count=None,
                          metadata={}, outputs=[], source=code.splitlines(keepends=True)))
    notebook = dict(cells=cells, metadata=dict(kernelspec=dict(
        display_name="Python 3", language="python", name="python3")), nbformat=4, nbformat_minor=5)
    (output / "train.ipynb").write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    metadata = dict(id=kernel_id, title=_title(kernel_id),
                    code_file="train.ipynb", language="python", kernel_type="notebook",
                    is_private="true", enable_gpu="false", enable_tpu="true",
                    enable_internet="true", machine_shape="TpuV5E8",
                    dataset_sources=[data_id, source_id], competition_sources=[],
                    kernel_sources=[], model_sources=[])
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", dest="from_scratch", action="store_false",
                        help="Resume a checkpoint instead of initializing from scratch")
    parser.add_argument("--source-id", help="Separate source dataset for the legacy Phi profile")
    parser.add_argument("--prepared", type=Path, help="PC16 data directory from python -m app.pc_prepare")
    parser.add_argument("--kernel-id", required=True)
    parser.add_argument("--data-id", required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--layers", type=int)
    args = parser.parse_args()
    if args.prepared is not None:
        if not args.from_scratch or args.checkpoint or args.source_id or args.layers is not None:
            parser.error("--prepared selects fresh PC16 training with embedded sources and fixed layers")
        print(export_pc(args.output, args.prepared, args.kernel_id, args.data_id,
                        epochs=16 if args.epochs is None else args.epochs))
    else:
        if not args.source_id:
            parser.error("Provide --prepared for PC16 or --source-id for the Phi model")
        print(export(args.output, args.checkpoint, args.source_id, args.kernel_id, args.data_id,
                     160 if args.epochs is None else args.epochs,
                     14 if args.layers is None else args.layers, args.from_scratch))
