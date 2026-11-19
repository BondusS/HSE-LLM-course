#!/usr/bin/env python3
"""Один короткий запрос. Текст запроса и ответа не печатается."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


def shortest(path: Path) -> dict:
    best = None
    best_n = None
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            size = sum(len(item.get("content") or "") for item in row.get("messages") or [])
            if best_n is None or size < best_n:
                best = row
                best_n = size
    if best is None:
        raise SystemExit("no requests")
    return best


def main() -> int:
    url = os.environ.get("URL", "http://localhost:8000").rstrip("/")
    data = Path(os.environ.get("DATA", "data/requests.jsonl"))
    body = dict(shortest(data))
    body["stream"] = False
    body["max_tokens"] = 32
    body.pop("stream_options", None)
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        print(f"fail: http {exc.code}")
        return 1
    except urllib.error.URLError as exc:
        print(f"fail: {type(exc.reason).__name__}")
        return 1
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        print("fail: non-json response")
        return 1
    try:
        message = payload["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        print("fail: no message")
        return 1
    text = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    if "<think>" in text or "</think>" in text or str(reasoning).strip():
        print("fail: thinking markers present")
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
