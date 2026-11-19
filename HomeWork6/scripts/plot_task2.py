#!/usr/bin/env python3
"""График P90 E2E от RPM для пары со spec decode и без него."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics import to_seconds


def load(path: Path):
    series = {"nospec": {}, "spec": {}}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            role = row.get("role") or ""
            if row.get("status") != "ok" or role not in series:
                continue
            try:
                rpm = float(row["rpm"])
                if row.get("p90_seconds"):
                    value = float(row["p90_seconds"])
                else:
                    value = to_seconds(float(row["p90_latency"]), row.get("unit") or None)
            except (KeyError, TypeError, ValueError):
                continue
            series[role][rpm] = value
    return series


def main() -> int:
    src = Path("results/task2/summary.csv")
    if not src.is_file():
        print(f"missing {src}", file=sys.stderr)
        return 0
    series = load(src)
    if not series["nospec"] or not series["spec"]:
        print("not enough task2 points", file=sys.stderr)
        return 0
    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    for role, label in (("nospec", "без spec"), ("spec", "со spec")):
        xs = sorted(series[role])
        ax.plot(xs, [series[role][item] for item in xs], marker="o", label=label)
    crossover = None
    for rpm in sorted(set(series["nospec"]) & set(series["spec"])):
        if series["spec"][rpm] > series["nospec"][rpm]:
            crossover = rpm
            break
    note = Path("results/task2/crossover.txt")
    note.parent.mkdir(parents=True, exist_ok=True)
    if crossover is None:
        note.write_text("crossover_rpm=\n", encoding="utf-8")
    else:
        ax.scatter([crossover], [series["spec"][crossover]], color="crimson", zorder=5)
        ax.annotate(
            "spec хуже",
            (crossover, series["spec"][crossover]),
            textcoords="offset points",
            xytext=(8, 8),
        )
        note.write_text(f"crossover_rpm={crossover:g}\n", encoding="utf-8")
    ax.set_xlabel("RPM")
    ax.set_ylabel("P90 E2E, с")
    ax.set_title("P90 latency и нагрузка: speculative decoding")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    dest = Path("results/figures")
    dest.mkdir(parents=True, exist_ok=True)
    outfile = dest / "task2_p90.png"
    fig.savefig(outfile)
    print(f"wrote {outfile}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
