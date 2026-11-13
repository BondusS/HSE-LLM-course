'''Unroll Team-ACE/ToolACE into train and validation JSONL.

The dataset is downloaded only when this script runs.
'''

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from constants import DATASET_ID, DATASET_SPLIT, SEED, VAL_FRACTION
from parse_calls import (
    ToolAceParseError,
    looks_like_toolace_calls,
    parse_toolace_assistant,
    to_openai_tool,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'

ROLES = {
    'human': 'user',
    'user': 'user',
    'gpt': 'assistant',
    'assistant': 'assistant',
    'tool': 'tool',
    'observation': 'tool',
    'function': 'tool',
}


def dataset_revision() -> tuple[str | None, str | None]:
    try:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(DATASET_ID)
        sha = getattr(info, 'sha', None) or getattr(info, 'id', None)
        return (None if sha is None else str(sha)), None
    except Exception as exc:
        return None, str(exc)


def extract_tools(system: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    best: list[Any] = []
    start = 0
    while True:
        pos = system.find('[', start)
        if pos < 0:
            break
        try:
            value, offset = decoder.raw_decode(system, pos)
        except json.JSONDecodeError:
            start = pos + 1
            continue
        if offset <= pos:
            start = pos + 1
            continue
        names_ok = (
            isinstance(value, list)
            and bool(value)
            and all(isinstance(item, dict) and isinstance(item.get('name'), str) for item in value)
        )
        if names_ok and len(value) > len(best):
            best = value
        start = offset
    return [to_openai_tool(item) for item in best]


def _text(turn: dict[str, Any]) -> str:
    value = turn.get('value', turn.get('content', ''))
    return value if isinstance(value, str) else ''


def _tool_name(value: str) -> str | None:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict) and isinstance(parsed.get('name'), str):
        return parsed['name']
    if (
        isinstance(parsed, list)
        and len(parsed) == 1
        and isinstance(parsed[0], dict)
        and isinstance(parsed[0].get('name'), str)
    ):
        return parsed[0]['name']
    return None


def dialogue_to_examples(
    row: dict[str, Any],
    dialogue_id: int,
) -> tuple[list[dict[str, Any]], str | None]:
    conversations = row.get('conversations')
    if not isinstance(conversations, list):
        return [], 'bad_row'
    system = row.get('system') or ''
    if not isinstance(system, str):
        system = str(system)
    tools = extract_tools(system)
    if not tools:
        return [], 'no_tools'
    kept: list[tuple[int, str, str]] = []
    for index, turn in enumerate(conversations):
        if not isinstance(turn, dict):
            return [], 'bad_row'
        raw_role = str(turn.get('from', turn.get('role', ''))).strip().lower()
        if raw_role in {'system', 'sys'}:
            continue
        role = ROLES.get(raw_role)
        if role is None:
            return [], 'unknown_role'
        kept.append((index, role, _text(turn)))
    parsed: dict[int, list[dict[str, Any]]] = {}
    for index, role, text in kept:
        if role != 'assistant':
            continue
        if looks_like_toolace_calls(text):
            try:
                parsed[index] = parse_toolace_assistant(text)
            except ToolAceParseError:
                return [], 'bad_call'
        else:
            parsed[index] = []
    if not any(role == 'assistant' for _, role, _ in kept):
        return [], 'no_assistant'
    examples = []
    for position, (index, role, text) in enumerate(kept):
        if role != 'assistant':
            continue
        examples.append({
            'dialogue_id': dialogue_id,
            'turn_index': index,
            'messages': _history(kept[:position], dialogue_id, parsed),
            'tools': tools,
            'gold_calls': parsed[index],
            'gold_text': text,
        })
    return examples, None


def _history(
    prefix: list[tuple[int, str, str]],
    dialogue_id: int,
    parsed: dict[int, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    pending: list[str] = []
    for index, role, text in prefix:
        if role == 'user':
            messages.append({'role': 'user', 'content': text})
            continue
        if role == 'assistant':
            calls = parsed.get(index) or []
            if not calls:
                messages.append({'role': 'assistant', 'content': text})
                continue
            tool_calls = []
            for number, call in enumerate(calls):
                call_id = 'call_%s_%s_%s' % (dialogue_id, index, number)
                pending.append(call_id)
                tool_calls.append({
                    'id': call_id,
                    'type': 'function',
                    'function': {
                        'name': call['name'],
                        'arguments': json.dumps(call.get('arguments') or {}, ensure_ascii=False),
                    },
                })
            messages.append({'role': 'assistant', 'content': '', 'tool_calls': tool_calls})
            continue
        message: dict[str, Any] = {'role': 'tool', 'content': text}
        name = _tool_name(text)
        if name:
            message['name'] = name
        if pending:
            message['tool_call_id'] = pending.pop(0)
        messages.append(message)
    return messages


def split_indices(
    n_rows: int,
    seed: int = SEED,
    val_fraction: float = VAL_FRACTION,
) -> tuple[list[int], list[int]]:
    order = list(range(n_rows))
    random.Random(seed).shuffle(order)
    if n_rows == 0:
        return [], []
    n_val = min(n_rows, max(1, int(round(n_rows * val_fraction))))
    if n_rows > 1:
        n_val = min(n_rows - 1, n_val)
    return order[n_val:], order[:n_val]


def percentile_summary(values: list[int]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    last = len(ordered) - 1
    summary: dict[str, float] = {}
    for pct in (0, 50, 90, 95, 99, 100):
        pos = last * pct / 100
        lo = int(pos)
        hi = min(lo + 1, last)
        weight = pos - lo
        summary['p%s' % pct] = round(ordered[lo] * (1 - weight) + ordered[hi] * weight, 1)
    return summary


def _chars(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
    return len(json.dumps({'messages': messages, 'tools': tools}, ensure_ascii=False))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
        encoding='utf-8',
    )


def main() -> None:
    from datasets import load_dataset

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    revision, revision_error = dataset_revision()
    dataset = load_dataset(DATASET_ID, split=DATASET_SPLIT)
    train_ids, _val_ids = split_indices(len(dataset))
    train_set = set(train_ids)
    buckets: dict[str, list[dict[str, Any]]] = {'train': [], 'val': []}
    skipped: dict[str, int] = {}
    kept = {'train': 0, 'val': 0}
    tools_per: list[int] = []
    prompt_lens: list[int] = []
    gold_lens: list[int] = []
    n_call = 0
    n_nocall = 0
    for dialogue_id, row in enumerate(dataset):
        examples, reason = dialogue_to_examples(dict(row), dialogue_id)
        if reason or not examples:
            key = reason or 'empty'
            skipped[key] = skipped.get(key, 0) + 1
            continue
        split = 'train' if dialogue_id in train_set else 'val'
        kept[split] += 1
        tools_per.append(len(examples[0]['tools']))
        for example in examples:
            buckets[split].append(example)
            prompt_lens.append(_chars(example['messages'], example['tools']))
            gold_lens.append(len(example['gold_text']))
            if example['gold_calls']:
                n_call += 1
            else:
                n_nocall += 1
    _write_jsonl(DATA_DIR / 'train.jsonl', buckets['train'])
    _write_jsonl(DATA_DIR / 'val.jsonl', buckets['val'])
    total_turns = n_call + n_nocall
    eda = {
        'n_dialogues_raw': len(dataset),
        'n_dialogues_kept': kept['train'] + kept['val'],
        'kept_dialogues': kept,
        'n_turns': total_turns,
        'n_call_turns': n_call,
        'n_nocall_turns': n_nocall,
        'call_ratio': None if total_turns == 0 else n_call / total_turns,
        'skipped': skipped,
        'tools_per_dialogue': percentile_summary(tools_per),
        'prompt_chars': percentile_summary(prompt_lens),
        'gold_chars': percentile_summary(gold_lens),
        'languages': 'en+zh kept, no rebalance',
    }
    manifest = {
        'dataset_id': DATASET_ID,
        'revision': revision,
        'revision_error': revision_error,
        'split': DATASET_SPLIT,
        'seed': SEED,
        'val_fraction': VAL_FRACTION,
        'n_train_rows': len(buckets['train']),
        'n_val_rows': len(buckets['val']),
        'n_train_dialogues': kept['train'],
        'n_val_dialogues': kept['val'],
    }
    (DATA_DIR / 'eda.json').write_text(json.dumps(eda, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (DATA_DIR / 'manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print('kept', kept, 'rows', len(buckets['train']), len(buckets['val']), 'skipped', skipped)


if __name__ == '__main__':
    main()
