"""Queue the HomeWork4 runs.

A failed config is recorded by train.py and does not stop the queue.
Re-running skips a config that already has summary.json with status ok.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from experiments import BY_NAME, EXPERIMENTS, MANIFEST_PATH, ROOT, RUNS_DIR, SMOKE_DIR, SMOKE_NAMES

TRAIN = ROOT / "train.py"


def load_summary(directory: Path) -> dict | None:
    path = directory / "summary.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def succeeded(summary: dict | None, smoke: bool) -> bool:
    return bool(summary) and summary.get("status") == "ok" and bool(summary.get("smoke")) is smoke


def retire(out: Path) -> None:
    if not out.exists():
        return
    stale = out.with_name(out.name + ".stale")
    index = 2
    while stale.exists():
        stale = out.with_name(f"{out.name}.stale{index}")
        index += 1
    out.rename(stale)


def preflight() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Run this on the rented A100.")
    props = torch.cuda.get_device_properties(0)
    print(
        f"GPU: {torch.cuda.get_device_name(0)}  {props.total_memory / 2**30:.1f} GiB",
        flush=True,
    )
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"missing {MANIFEST_PATH}. Run prepare_data.py first.")


def run_one(name: str, output_dir: Path, smoke: bool, force: bool) -> int:
    summary = load_summary(output_dir)
    if not force and succeeded(summary, smoke):
        print(f"skip {name}: summary.json already exists", flush=True)
        return 0
    retire(output_dir)
    cmd = [sys.executable, str(TRAIN), "--name", name, "--output-dir", str(output_dir)]
    if smoke:
        cmd.append("--smoke")
    print("\n=== " + name + (" smoke" if smoke else "") + " ===", flush=True)
    print(" ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("HF_DISABLE_TELEMETRY", "1")
    completed = subprocess.run(cmd, cwd=ROOT, env=env)
    if completed.returncode != 0:
        print(f"FAILED {name} (exit {completed.returncode}); continuing", flush=True)
    return completed.returncode


def selected_names(only: list[str] | None, smoke: bool) -> list[str]:
    if only:
        unknown = [name for name in only if name not in BY_NAME]
        if unknown:
            raise SystemExit("unknown experiment: " + ", ".join(unknown))
        return list(only)
    if smoke:
        return list(SMOKE_NAMES)
    return [experiment["name"] for experiment in EXPERIMENTS]


def write_index() -> None:
    index = []
    for folder in (RUNS_DIR, SMOKE_DIR):
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*/summary.json")):
            if ".stale" in path.parent.name:
                continue
            summary = json.loads(path.read_text(encoding="utf-8"))
            index.append({
                "dir": str(path.parent.relative_to(ROOT)),
                "name": summary.get("name"),
                "status": summary.get("status"),
                "smoke": summary.get("smoke"),
                "error_type": summary.get("error_type"),
                "train_seconds": summary.get("train_seconds"),
                "peak_allocated_gib": summary.get("peak_allocated_gib"),
            })
    destination = RUNS_DIR.parent / "index.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the HomeWork4 queue")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    preflight()
    root = SMOKE_DIR if args.smoke else RUNS_DIR
    root.mkdir(parents=True, exist_ok=True)
    failures = 0
    for name in selected_names(args.only, args.smoke):
        failures += run_one(name, root / name, args.smoke, args.force) != 0
    write_index()
    print(f"\nqueue finished, failures={failures}. summaries in {root}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
