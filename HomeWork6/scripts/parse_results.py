#!/usr/bin/env python3
"""Собрать csv из manifest.tsv и каталогов profile AIPerf."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from metrics import load_error_rate, load_latency, to_seconds, warn_profile

EXTRA = [
    "mean_latency",
    "p90_latency",
    "unit",
    "error_rate",
    "metric_name",
    "speedup",
    "p90_seconds",
    "sla_pass",
]


def fmt(value):
    if value is None:
        return ""
    return f"{value:.6f}"


def sla_label(p90_seconds, error_rate, limit: float) -> str:
    if p90_seconds is None:
        return ""
    if p90_seconds >= limit:
        return "fail"
    if error_rate is None:
        return "latency_only"
    return "pass" if error_rate < 0.01 else "fail"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", default="")
    parser.add_argument("--baseline-role", default="")
    parser.add_argument("--sla-seconds", type=float, default=15.0)
    args = parser.parse_args()

    with args.manifest.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        print(f"empty manifest: {args.manifest}", file=sys.stderr)
        args.output.write_text("", encoding="utf-8")
        return 0

    enriched = []
    for row in rows:
        profile = Path(row.get("profile_dir") or "")
        latency = load_latency(profile)
        if latency is None and row.get("status") == "ok":
            print(
                f"no latency metric for {row.get('config')} {row.get('rpm', '')}",
                file=sys.stderr,
            )
            warn_profile(profile)
        error_rate = load_error_rate(profile)
        mean = p90 = p90_seconds = None
        unit = metric_name = ""
        if latency is not None:
            mean = latency["mean"]
            p90 = latency["p90"]
            unit = latency.get("unit") or ""
            metric_name = latency.get("name") or ""
            p90_seconds = to_seconds(p90, unit or None)
        item = dict(row)
        item.update(
            {
                "mean_latency": mean,
                "p90_latency": p90,
                "unit": unit,
                "error_rate": error_rate,
                "metric_name": metric_name,
                "p90_seconds": p90_seconds,
                "speedup": None,
                "sla_pass": sla_label(p90_seconds, error_rate, args.sla_seconds),
            }
        )
        enriched.append(item)
        print(
            f"{item.get('config', '')} rpm={item.get('rpm', '')} "
            f"mean={fmt(mean)} p90={fmt(p90)} {unit} metric={metric_name}"
        )

    baselines = {}
    if args.baseline:
        for item in enriched:
            if item.get("config") == args.baseline and item["mean_latency"] is not None:
                baselines[item.get("rpm") or ""] = item["mean_latency"]
    elif args.baseline_role:
        for item in enriched:
            if item.get("role") == args.baseline_role and item["mean_latency"] is not None:
                baselines[item.get("rpm") or ""] = item["mean_latency"]

    for item in enriched:
        base = baselines.get(item.get("rpm") or "")
        if base and item["mean_latency"]:
            item["speedup"] = base / item["mean_latency"]

    fieldnames = list(rows[0].keys())
    for name in EXTRA:
        if name not in fieldnames:
            fieldnames.append(name)
    with args.output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for item in enriched:
            out = dict(item)
            for key in ("mean_latency", "p90_latency", "error_rate", "speedup", "p90_seconds"):
                out[key] = fmt(item[key])
            writer.writerow(out)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
