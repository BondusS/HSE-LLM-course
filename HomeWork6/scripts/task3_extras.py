#!/usr/bin/env python3
"""Дополнительные RPM для SLA-поиска. Печатает числа по одному на строку."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def passed(row) -> bool:
    if not row or row.get("status") != "ok":
        return False
    return row.get("sla_pass") in {"pass", "latency_only"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--phase", choices=("conditional", "midpoint"), required=True)
    args = parser.parse_args()
    if not args.summary.is_file():
        return 0
    with args.summary.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_rpm = {}
    for row in rows:
        try:
            rpm = int(float(row["rpm"]))
        except (KeyError, TypeError, ValueError):
            continue
        by_rpm[rpm] = row

    if args.phase == "conditional":
        row60 = by_rpm.get(60)
        if row60 is not None and not passed(row60) and 30 not in by_rpm:
            print(30)
        if passed(by_rpm.get(720)) and 960 not in by_rpm:
            print(960)
        return 0

    last_pass = None
    first_fail = None
    for rpm in sorted(by_rpm):
        if passed(by_rpm[rpm]):
            last_pass = rpm
        elif last_pass is not None and first_fail is None and rpm > last_pass:
            first_fail = rpm
    if last_pass is None or first_fail is None or first_fail - last_pass <= 120:
        return 0
    mid = (last_pass + first_fail) // 2
    if mid not in by_rpm and last_pass < mid < first_fail:
        print(mid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
