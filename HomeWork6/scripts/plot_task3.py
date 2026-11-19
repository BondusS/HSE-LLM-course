#!/usr/bin/env python3
"""График P90 E2E от RPM и точки SLA 15 с."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics import to_seconds


def passed(row) -> bool:
    return row.get("status") == "ok" and row.get("sla_pass") in {"pass", "latency_only"}


def main() -> int:
    src = Path("results/task3/summary.csv")
    if not src.is_file():
        print(f"missing {src}", file=sys.stderr)
        return 0
    points = []
    with src.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("status") != "ok":
                continue
            try:
                rpm = float(row["rpm"])
                if row.get("p90_seconds"):
                    value = float(row["p90_seconds"])
                else:
                    value = to_seconds(float(row["p90_latency"]), row.get("unit") or None)
            except (KeyError, TypeError, ValueError):
                continue
            points.append((rpm, value, passed(row)))
    if not points:
        print("not enough task3 points", file=sys.stderr)
        return 0
    points.sort()
    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    ax.plot([item[0] for item in points], [item[1] for item in points], marker="o", color="#1f4e79")
    ax.axhline(15, color="#b45309", linestyle="--", label="SLA 15 с")
    passes = [item for item in points if item[2]]
    fails = [item for item in points if not item[2]]
    max_pass = max(passes, key=lambda item: item[0])[0] if passes else None
    first_fail = None
    for rpm, _value, ok in points:
        if ok:
            continue
        if max_pass is None or rpm > max_pass:
            first_fail = rpm
            break
    if max_pass is None and fails:
        first_fail = fails[0][0]
    if max_pass is not None:
        y = next(item[1] for item in points if item[0] == max_pass)
        ax.scatter([max_pass], [y], color="#15803d", s=80, zorder=5, label=f"макс. RPM {max_pass:g}")
    if first_fail is not None:
        y = next(item[1] for item in points if item[0] == first_fail)
        ax.scatter([first_fail], [y], color="crimson", marker="X", s=90, zorder=5, label=f"SLA не выполнен {first_fail:g}")
    note = Path("results/task3/sla_points.txt")
    max_text = "" if max_pass is None else f"{max_pass:g}"
    fail_text = "" if first_fail is None else f"{first_fail:g}"
    note.write_text(
        f"max_pass_rpm={max_text}\nfirst_fail_rpm={fail_text}\n",
        encoding="utf-8",
    )
    ax.set_xlabel("RPM")
    ax.set_ylabel("P90 E2E, с")
    ax.set_title("Нагрузочный тест: P90 E2E и SLA 15 с")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    dest = Path("results/figures")
    dest.mkdir(parents=True, exist_ok=True)
    outfile = dest / "task3_sla.png"
    fig.savefig(outfile)
    print(f"wrote {outfile}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
