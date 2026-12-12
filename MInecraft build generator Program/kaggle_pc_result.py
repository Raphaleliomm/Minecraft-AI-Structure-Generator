"""Fetch one finished PC16 TPU result from Kaggle and install it locally."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import zipfile

from app.paths import PROJECT_ROOT, RUNS_DIR


def kaggle(*args):
    result = subprocess.run(["kaggle", "kernels", *args], capture_output=True, text=True,
                            errors="replace", timeout=180)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip()


def check_result(folder, source):
    """Match the best validation epoch, exact vocabularies and data report."""
    report = folder / "data_report.json"
    if report.read_bytes() != (source / report.name).read_bytes():
        raise ValueError("This result used a different dataset")
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    if not metrics or any(row["epoch"] != n or not math.isfinite(row["validation_ce"])
                          for n, row in enumerate(metrics, 1)):
        raise ValueError("Missing or invalid validation history")
    best = min(metrics, key=lambda row: row["validation_ce"])
    with zipfile.ZipFile(folder / "dit_pc16.zip") as archive:
        manifest = json.loads(archive.read("runs/dit_pc16/manifest.json"))
        for name in ("block_vocab.json", "prompt_vocab.json"):
            if hashlib.sha256((source / name).read_bytes()).hexdigest() != manifest["sha256"][name]:
                raise ValueError(f"{name} differs from training export")
        if (manifest["epoch"] != best["epoch"] or not best["saved"]
                or manifest["loss"] != best["validation_ce"]):
            raise ValueError("Checkpoint does not match the best validation epoch")
    return best


def collect(export, version, *, wait=False, runs_dir=RUNS_DIR):
    export = Path(export).resolve()
    meta = json.loads((export / "kernel-metadata.json").read_text(encoding="utf-8"))
    ref = meta["id"]
    if version < 1 or not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", ref):
        raise ValueError("Invalid kernel or version")
    destination = export / f"result-v{version}"
    if not destination.exists():
        deadline = time.monotonic() + 24 * 3600
        failures = 0
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError("Stopped waiting after 24 hours. Rerun to check the same version.")
            try:
                status = kaggle("status", f"{ref}/{version}")
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                failures += 1
                if not wait or failures >= 5:
                    raise
                print("Status check failed, retrying:", exc, flush=True)
                time.sleep(120)
                continue
            failures = 0
            print(time.strftime("%Y-%m-%d %H:%M:%S"), status, flush=True)
            if "KernelWorkerStatus.COMPLETE" in status:
                break
            if "KernelWorkerStatus.QUEUED" not in status and "KernelWorkerStatus.RUNNING" not in status:
                raise RuntimeError("No complete output. Check the Kaggle notebook log.")
            if not wait:
                return None
            time.sleep(120)
        # Pin the download even if another run has since started on the same slug.
        with tempfile.TemporaryDirectory(dir=export) as temp:
            folder = Path(temp) / "download"
            folder.mkdir()
            kaggle("output", f"{ref}/{version}", "-p", str(folder), "--file-pattern",
                   r"^(dit_pc16\.zip|metrics\.json|data_report\.json)$")
            check_result(folder, export / "data-upload")
            folder.rename(destination)
    best = check_result(destination, export / "data-upload")
    print("Best epoch", json.dumps(best))
    bundle = destination / "dit_pc16.zip"
    print(bundle, "SHA-256", hashlib.sha256(bundle.read_bytes()).hexdigest())
    # Keep PyTorch out of memory while the notebook is queued.
    from app.pc_bundle import install_bundle
    return install_bundle(bundle, runs_dir=runs_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="Local PC16 Kaggle export folder")
    parser.add_argument("--version", type=int, required=True, help="Kaggle notebook version")
    parser.add_argument("--wait", action="store_true", help="Check status every two minutes for up to 24h")
    parser.add_argument("--example", help="After installation, run this prompt once offline on CPU")
    args = parser.parse_args()
    try:
        path = collect(args.export, args.version, wait=args.wait)
        if path is not None:
            print("Installed", path)
            if args.example:
                output = args.export / f"result-v{args.version}" / "example.schem"
                subprocess.run([sys.executable, str(PROJECT_ROOT / "generate.py"), args.example,
                                "--device", "cpu", "--offline", "--run-dir", str(path),
                                "--seed", "42", "--output", str(output)], check=True)
    except subprocess.CalledProcessError:
        parser.exit(1, "The model was installed but the example failed.\n")
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.TimeoutExpired, zipfile.BadZipFile) as exc:
        parser.exit(1, f"PC16 download failed: {exc}\n")
