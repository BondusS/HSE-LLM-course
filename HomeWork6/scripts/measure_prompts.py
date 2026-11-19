#!/usr/bin/env python3
"""Длины запросов без печати текста. Токенизатор качается только на GPU-машине."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def percentile(values, q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * q))
    return ordered[index]


def records(path: Path):
    rows = []
    empty = 0
    with path.open(encoding="utf-8") as fh:
        for number, line in enumerate(fh, start=1):
            if not line.strip():
                empty += 1
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"bad json at line {number}", file=sys.stderr)
                raise
    return rows, empty


def char_lengths(rows):
    chars = []
    messages = []
    for row in rows:
        payload = row.get("messages") or []
        messages.append(len(payload))
        chars.append(sum(len(item.get("content") or "") for item in payload))
    return chars, messages


def token_lengths(rows):
    try:
        from transformers import AutoTokenizer
    except Exception as exc:
        print(f"tokenizer import failed: {type(exc).__name__}", file=sys.stderr)
        return None
    try:
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    except Exception as exc:
        print(f"tokenizer download failed: {type(exc).__name__}", file=sys.stderr)
        return None
    lengths = []
    for row in rows:
        messages = row.get("messages") or []
        try:
            tokens = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                enable_thinking=False,
            )
        except Exception:
            text = "\n".join(item.get("content") or "" for item in messages)
            tokens = tokenizer.encode(text)
        lengths.append(len(tokens))
    return lengths


def context_limit(chars_only: bool) -> int:
    if chars_only:
        return 40960
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained("Qwen/Qwen3-8B")
        return int(config.max_position_embeddings)
    except Exception as exc:
        print(f"config download failed: {type(exc).__name__}", file=sys.stderr)
        return 40960


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/requests.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results/prompt_stats.json"))
    parser.add_argument("--chars-only", action="store_true")
    parser.add_argument("--generation-tokens", type=int, default=512)
    args = parser.parse_args()
    if not args.data.is_file():
        print(f"missing {args.data}", file=sys.stderr)
        return 1
    rows, empty = records(args.data)
    chars, messages = char_lengths(rows)
    limit = context_limit(args.chars_only)
    if args.chars_only:
        tokens = [value // 4 for value in chars]
        source = "chars_div_4"
    else:
        loaded = token_lengths(rows)
        if loaded is None:
            tokens = [value // 4 for value in chars]
            source = "chars_div_4"
        else:
            tokens = loaded
            source = "tokenizer"
    gen = args.generation_tokens
    stats = {
        "records": len(rows),
        "empty_lines": empty,
        "file_bytes": args.data.stat().st_size,
        "messages_min": min(messages) if messages else 0,
        "messages_max": max(messages) if messages else 0,
        "chars_min": min(chars) if chars else 0,
        "chars_p50": percentile(chars, 0.5),
        "chars_p90": percentile(chars, 0.9),
        "chars_p99": percentile(chars, 0.99),
        "chars_max": max(chars) if chars else 0,
        "token_source": source,
        "tokens_min": min(tokens) if tokens else 0,
        "tokens_p50": percentile(tokens, 0.5),
        "tokens_p90": percentile(tokens, 0.9),
        "tokens_p99": percentile(tokens, 0.99),
        "tokens_max": max(tokens) if tokens else 0,
        "context_limit": limit,
        "generation_tokens": gen,
        "over_context": sum(1 for value in tokens if value + gen > limit),
        "over_32768": sum(1 for value in tokens if value + gen > 32768),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(
        f"records={stats['records']} chars_p50={stats['chars_p50']} "
        f"tokens_max={stats['tokens_max']} over_context={stats['over_context']} "
        f"source={source}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
