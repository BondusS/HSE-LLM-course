#!/usr/bin/env python3
"""Напечатать конфиг с наименьшим mean E2E среди успешных строк."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--among", default="")
    args = parser.parse_args()
    allowed = {name for name in args.among.split(",") if name}
    best_name = ""
    best_mean = None
    with args.summary.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("status") != "ok":
                continue
            name = row.get("config") or ""
            if allowed and name not in allowed:
                continue
            try:
                mean = float(row.get("mean_latency") or "")
            except ValueError:
                continue
            if best_mean is None or mean < best_mean:
                best_mean = mean
                best_name = name
    if not best_name:
        print("no successful config", file=sys.stderr)
        return 1
    print(best_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
