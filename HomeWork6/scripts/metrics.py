"""Разбор артефактов AIPerf: E2E latency и доля ошибок.

Имена полей в экспорте 0.13.0 заранее не зафиксированы, поэтому читаются
небольшие json/csv и выбирается метрика request latency, а не TTFT.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

LATENCY_HINTS = ("request_latency", "end_to_end", "e2e_latency", "e2e")
SKIP_HINTS = ("time_to_first", "ttft", "inter_token", "itl", "tpot")
ERROR_KEYS = {
    "error_request_count",
    "failed_requests",
    "num_errors",
    "error_count",
    "errors",
    "failed",
}
OK_KEYS = {
    "completed_request_count",
    "successful_requests",
    "success_count",
    "completed",
}
TOTAL_KEYS = {"total_requests", "request_count", "num_requests"}


def to_seconds(value: float, unit: str | None) -> float:
    name = (unit or "").lower()
    if "ms" in name or "milli" in name:
        return value / 1000.0
    if "us" in name or "micro" in name:
        return value / 1_000_000.0
    if name in {"s", "sec", "second", "seconds"}:
        return value
    if value > 200:
        return value / 1000.0
    return value


def _num(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _mean_p90(node: dict):
    mean = None
    for key in ("avg", "mean", "average"):
        if key in node:
            mean = _num(node[key])
            if mean is not None:
                break
    p90 = _num(node.get("p90"))
    if p90 is None:
        for key in ("90%", "percentile_90", "p90.0"):
            if key in node:
                p90 = _num(node[key])
                break
    if mean is None or p90 is None:
        percentiles = node.get("percentiles")
        if isinstance(percentiles, dict) and p90 is None:
            p90 = _num(percentiles.get("90") or percentiles.get("p90"))
    if mean is None or p90 is None:
        return None
    unit = node.get("unit")
    return mean, p90, unit if isinstance(unit, str) else None


def _score(name: str, path: str) -> int:
    lowered = name.lower().replace(" ", "_").replace("-", "_")
    score = 0
    if "request_latency" in lowered:
        score += 100
    elif "end_to_end" in lowered or lowered in {"e2e", "e2e_latency"}:
        score += 80
    elif "latency" in lowered:
        score += 20
    else:
        score -= 100
    if any(hint in lowered for hint in SKIP_HINTS):
        score -= 50
    if "benchmark" in path:
        score += 40
    if "warmup" in path:
        score -= 200
    return score


def _walk(node, path, found, depth: int = 0) -> None:
    if depth > 8:
        return
    if isinstance(node, dict):
        parsed = _mean_p90(node)
        label = ""
        for key in ("name", "metric", "stat"):
            if isinstance(node.get(key), str):
                label = node[key]
                break
        if not label and path:
            label = path[-1]
        if parsed is not None and any(
            hint in label.lower() for hint in ("latency", "e2e")
        ):
            mean, p90, unit = parsed
            joined = "/".join(path)
            found.append(
                {
                    "mean": mean,
                    "p90": p90,
                    "unit": unit,
                    "name": label,
                    "score": _score(label, joined),
                }
            )
        for key, value in node.items():
            if key in {"name", "metric"}:
                continue
            _walk(value, path + [str(key)], found, depth + 1)
    elif isinstance(node, list) and len(node) <= 40:
        for item in node:
            _walk(item, path, found, depth + 1)


def _unit_from_name(name: str):
    lowered = name.lower()
    if "ms" in lowered or "milli" in lowered:
        return "ms"
    if lowered.endswith("(s)") or "seconds" in lowered:
        return "s"
    return None


def _read_csv(path: Path) -> list:
    found = []
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 2:
        return found
    header = [cell.strip().lower() for cell in rows[0]]

    def col(*needles: str):
        for needle in needles:
            for index, cell in enumerate(header):
                if cell == needle or needle in cell:
                    return index
        return None

    p90_i = col("p90")
    mean_i = col("avg", "mean", "average")
    unit_i = col("unit")
    name_i = col("metric", "name", "stat")
    if p90_i is None or mean_i is None:
        return found
    for row in rows[1:]:
        if max(p90_i, mean_i) >= len(row):
            continue
        mean = _num(row[mean_i])
        p90 = _num(row[p90_i])
        if mean is None or p90 is None:
            continue
        name = row[name_i] if name_i is not None and name_i < len(row) else path.name
        unit = row[unit_i] if unit_i is not None and unit_i < len(row) else None
        if not unit:
            unit = _unit_from_name(name)
        found.append(
            {
                "mean": mean,
                "p90": p90,
                "unit": unit,
                "name": name,
                "score": _score(name, name),
            }
        )
    return found


def _files(profile: Path) -> list:
    files = []
    for path in profile.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".json", ".csv"}:
            continue
        size = path.stat().st_size
        name = path.name.lower()
        if size > 80_000_000:
            continue
        if size > 2_000_000 and any(part in name for part in ("output", "record")):
            continue
        files.append(path)
    return sorted(files, key=lambda item: item.stat().st_size)


def _is_warmup(path: Path) -> bool:
    return "warmup" in path.parts


def _profiling_csv(profile: Path) -> Path | None:
    # Warmup — это 40 запросов при concurrency 8, без RPM. Файл короче,
    # и при равном score сводка забирала его вместо основного прогона.
    for path in (
        profile / "phases" / "profiling" / "profile_export_aiperf.csv",
        profile / "profile_export_aiperf.csv",
    ):
        if path.is_file() and not _is_warmup(path):
            return path
    return None


def _csv_avg(path: Path, metric: str):
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("Metric") or row.get("metric") or "").strip()
            if name == metric:
                return _num(row.get("avg"))
    return None


def _latency_from_csv(path: Path):
    rows = _read_csv(path)
    exact = [item for item in rows if item["name"].strip() == "Request Latency (ms)"]
    if exact:
        return exact[0]
    usable = []
    for item in rows:
        label = item["name"].lower().replace(" ", "_").replace("-", "_")
        if "request_latency" in label and "error_adjusted" not in label and item["score"] >= 0:
            usable.append(item)
    if not usable:
        return None
    return max(usable, key=lambda item: item["score"])


def load_latency(profile: Path):
    if not profile.is_dir():
        return None
    export = _profiling_csv(profile)
    if export is not None:
        parsed = _latency_from_csv(export)
        if parsed is not None:
            return parsed
    found = []
    for path in _files(profile):
        if _is_warmup(path):
            continue
        try:
            if path.suffix.lower() == ".json":
                payload = json.loads(path.read_text(encoding="utf-8"))
                _walk(payload, [str(path)], found)
            else:
                found.extend(_read_csv(path))
        except (OSError, json.JSONDecodeError, csv.Error, UnicodeError):
            continue
    if not found:
        return None
    best = max(found, key=lambda item: item["score"])
    if best["score"] < 0:
        return None
    return best


def _error_candidates(node, path, depth: int = 0):
    if depth > 6 or not isinstance(node, dict):
        return
    err = ok = total = None
    for key, value in node.items():
        number = _num(value)
        if number is None:
            continue
        lowered = key.lower()
        if lowered in ERROR_KEYS:
            err = number
        elif lowered in OK_KEYS:
            ok = number
        elif lowered in TOTAL_KEYS:
            total = number
    if err is not None and (ok is not None or total is not None):
        joined = "/".join(path)
        score = 10 + (30 if "benchmark" in joined else 0) - (200 if "warmup" in joined else 0)
        yield score, err, ok, total
    for key, value in node.items():
        if isinstance(value, dict):
            yield from _error_candidates(value, path + [str(key)], depth + 1)
        elif isinstance(value, list) and len(value) <= 20:
            for item in value:
                if isinstance(item, dict):
                    yield from _error_candidates(item, path + [str(key)], depth + 1)


def load_error_rate(profile: Path):
    if not profile.is_dir():
        return None
    export = _profiling_csv(profile)
    if export is not None:
        percent = _csv_avg(export, "Request Error Rate (%)")
        if percent is not None:
            return percent / 100.0
        errors = _csv_avg(export, "Error Request Count")
        done = _csv_avg(export, "Completed Requests (Success + Error)")
        if errors is not None and done is not None and done > 0:
            return errors / done
    best = None
    for path in _files(profile):
        if path.suffix.lower() != ".json" or _is_warmup(path):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError):
            continue
        for score, err, ok, total in _error_candidates(payload, [str(path)]):
            denom = (err + ok) if ok is not None else total
            if denom is None or denom <= 0:
                continue
            rate = err / denom
            if best is None or score > best[0]:
                best = (score, rate)
    return None if best is None else best[1]


def warn_profile(profile: Path) -> None:
    if not profile.is_dir():
        print(f"no profile dir: {profile}")
        return
    for path in _files(profile):
        if path.suffix.lower() != ".json" or path.stat().st_size > 2_000_000:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError):
            continue
        if isinstance(payload, dict):
            print(f"keys in {path.name}: {', '.join(list(payload)[:30])}")
