"""Queue every single-GPU configuration, then confirm the winners for 300 s.

Run this on the rented A100, from anywhere:

    python HomeWork2/run_experiments.py

Screening runs last 90 s (120 s if the config uses torch.compile, so the
compile itself is not the whole budget). The baseline is 300 s. After the
screen, the fastest eligible config and the fastest eligible combination are
repeated from scratch for 300 s. S in the report is the ratio of those 300 s
runs to the 300 s baseline.

A failed config (OOM, missing flash-attn, a bad kernel mix) is recorded and
does not stop the queue. Re-running skips a config that already has a
successful summary.json; pass --force to redo it.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from experiments import EXPERIMENTS


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TRAIN = ROOT / "train.py"


def summary_path(name: str) -> Path:
    return RESULTS / name / "summary.json"


def load_summary(name: str) -> dict | None:
    path = summary_path(name)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def succeeded(summary: dict | None) -> bool:
    return bool(summary) and isinstance(summary.get("tokens_per_second"), (int, float))


def preflight() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is not available. Rent the A100, enter this environment, then run this script."
        )
    print(f"GPU: {torch.cuda.get_device_name()}  "
          f"memory={torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB",
          flush=True)
    for module in ("flash_attn", "liger_kernel"):
        try:
            __import__(module)
            print(f"{module}: ok", flush=True)
        except ImportError:
            print(f"WARNING: {module} is not importable; configs that need it will fail and be recorded.",
                  flush=True)


def retire(out: Path) -> None:
    """train.py refuses an existing output directory, so a failed rerun needs a new path."""
    if not out.exists():
        return
    stale = out.with_name(out.name + ".stale")
    index = 2
    while stale.exists():
        stale = out.with_name(f"{out.name}.stale{index}")
        index += 1
    out.rename(stale)


def run_one(name: str, seconds: float, output_name: str, force: bool) -> int:
    if not force and succeeded(load_summary(output_name)):
        print(f"skip {output_name}: summary.json already exists", flush=True)
        return 0
    out = RESULTS / output_name
    retire(out)
    cmd = [
        sys.executable,
        str(TRAIN),
        "--config",
        name,
        "--seconds",
        str(seconds),
        "--output-dir",
        str(out),
    ]
    print(f"\n=== {output_name}  ({seconds:.0f}s) ===", flush=True)
    print(" ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    # A100 40 GB fragments the caching allocator on the template batch: several
    # GiB sit reserved while the next activation cannot find a contiguous block.
    # Same setting for every run, so it does not change the comparison.
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    completed = subprocess.run(cmd, cwd=ROOT, env=env)
    if completed.returncode != 0:
        print(f"FAILED {output_name} (exit {completed.returncode}); continuing", flush=True)
    return completed.returncode


def pick_finalists() -> list[dict]:
    """Fastest eligible screen, and the fastest combination if it is different."""
    ranked: list[tuple[float, dict]] = []
    for experiment in EXPERIMENTS:
        if experiment["name"] == "baseline" or experiment.get("eligible", True) is False:
            continue
        summary = load_summary(experiment["name"])
        if not succeeded(summary):
            continue
        ranked.append((float(summary["tokens_per_second"]), experiment))
    ranked.sort(key=lambda item: item[0], reverse=True)
    if not ranked:
        return []
    chosen = [ranked[0][1]]
    for _, experiment in ranked:
        if "+" in experiment["mechanism"] and experiment["name"] != chosen[0]["name"]:
            chosen.append(experiment)
            break
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the HomeWork2 A100 queue")
    parser.add_argument("--only", nargs="*", default=None, help="run these experiment names and stop")
    parser.add_argument("--force", action="store_true", help="redo a config even if summary.json exists")
    parser.add_argument("--screens-only", action="store_true", help="do not launch the 300 s confirmation runs")
    parser.add_argument("--confirm-only", action="store_true", help="only launch the 300 s confirmation runs")
    args = parser.parse_args()

    preflight()
    RESULTS.mkdir(parents=True, exist_ok=True)
    failures = 0

    if args.only:
        by_name = {item["name"]: item for item in EXPERIMENTS}
        for name in args.only:
            experiment = by_name[name]
            failures += run_one(name, experiment["seconds"], name, args.force) != 0
    elif not args.confirm_only:
        for experiment in EXPERIMENTS:
            failures += run_one(
                experiment["name"], experiment["seconds"], experiment["name"], args.force
            ) != 0

    if not args.only and not args.screens_only:
        for experiment in pick_finalists():
            output_name = f"{experiment['name']}_300s"
            failures += run_one(experiment["name"], 300, output_name, args.force) != 0

    index = []
    for path in sorted(RESULTS.glob("*/summary.json")):
        summary = json.loads(path.read_text())
        index.append({"dir": path.parent.name, **{
            key: summary.get(key)
            for key in (
                "name", "status", "tokens_per_second", "peak_allocated_gib",
                "validation_loss", "optimizer_steps", "error_type",
            )
        }})
    (RESULTS / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"\nqueue finished, failures={failures}. summaries in {RESULTS}", flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
