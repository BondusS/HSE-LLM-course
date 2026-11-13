'''Shaped and binary rewards for Qwen XML tool calls.'''

from __future__ import annotations

import itertools
import json
from collections import Counter
from typing import Any

from parse_calls import markup_error, parse_qwen_calls


def _load_json_maybe(value: Any) -> Any:
    if isinstance(value, str):
        if not value.strip():
            return []
        return json.loads(value)
    return value


def normalize_calls(calls: Any) -> list[dict[str, Any]]:
    loaded = _load_json_maybe(calls)
    normalized: list[dict[str, Any]] = []
    for call in loaded or []:
        if not isinstance(call, dict):
            continue
        name = call.get('name')
        arguments = call.get('arguments')
        if name is None and len(call) == 1:
            name, arguments = next(iter(call.items()))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        normalized.append({'name': str(name), 'arguments': arguments})
    return normalized


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == 'true':
            return True
        if lowered == 'false':
            return False
    return None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def values_equal(left: Any, right: Any) -> bool:
    if isinstance(left, list) or isinstance(right, list):
        if not isinstance(left, list) or not isinstance(right, list):
            return False
        return len(left) == len(right) and all(
            values_equal(item, other) for item, other in zip(left, right)
        )
    if isinstance(left, dict) or isinstance(right, dict):
        if not isinstance(left, dict) or not isinstance(right, dict):
            return False
        if set(left) != set(right):
            return False
        return all(values_equal(left[key], right[key]) for key in left)
    left_bool = _as_bool(left)
    right_bool = _as_bool(right)
    if left_bool is not None or right_bool is not None:
        return left_bool == right_bool
    if isinstance(left, str) and isinstance(right, str):
        return left.strip() == right.strip()
    left_num = _as_float(left)
    right_num = _as_float(right)
    if left_num is not None and right_num is not None:
        return left_num == right_num
    if isinstance(left, str) or isinstance(right, str):
        return str(left).strip() == str(right).strip()
    return left == right


def arg_accuracy(predicted: dict[str, Any], gold: dict[str, Any]) -> float:
    if not predicted and not gold:
        return 1.0
    correct = 0
    for key, value in gold.items():
        if key in predicted and values_equal(predicted[key], value):
            correct += 1
    extra = 0
    for key in predicted:
        if key not in gold:
            extra += 1
    denominator = len(gold) + extra
    if denominator == 0:
        return 1.0
    return correct / denominator


def name_f1(predicted: list[str], gold: list[str]) -> float:
    if not predicted and not gold:
        return 1.0
    if not predicted or not gold:
        return 0.0
    overlap = sum((Counter(predicted) & Counter(gold)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def _best_assignment(
    predicted: list[dict[str, Any]],
    gold: list[dict[str, Any]],
) -> tuple[float, int]:
    if not predicted or not gold:
        return 0.0, 0
    matched = min(len(predicted), len(gold))
    if len(predicted) <= 5 and len(gold) <= 5:
        best = 0.0
        if len(predicted) <= len(gold):
            choices = itertools.permutations(range(len(gold)), len(predicted))
            for choice in choices:
                total = 0.0
                for index, gold_index in enumerate(choice):
                    total += arg_accuracy(predicted[index], gold[gold_index])
                if total > best:
                    best = total
        else:
            choices = itertools.permutations(range(len(predicted)), len(gold))
            for choice in choices:
                total = 0.0
                for gold_index, pred_index in enumerate(choice):
                    total += arg_accuracy(predicted[pred_index], gold[gold_index])
                if total > best:
                    best = total
        return best, matched
    pairs: list[tuple[float, int, int]] = []
    for gold_index, gold_args in enumerate(gold):
        for pred_index, pred_args in enumerate(predicted):
            pairs.append((arg_accuracy(pred_args, gold_args), gold_index, pred_index))
    pairs.sort(key=lambda item: item[0], reverse=True)
    used_gold: set[int] = set()
    used_pred: set[int] = set()
    total = 0.0
    taken = 0
    for score, gold_index, pred_index in pairs:
        if gold_index in used_gold or pred_index in used_pred:
            continue
        used_gold.add(gold_index)
        used_pred.add(pred_index)
        total += score
        taken += 1
        if taken == matched:
            break
    return total, taken


def mean_arg_accuracy(
    predicted: list[dict[str, Any]],
    gold: list[dict[str, Any]],
) -> float:
    grouped_pred: dict[str, list[dict[str, Any]]] = {}
    grouped_gold: dict[str, list[dict[str, Any]]] = {}
    for call in predicted:
        grouped_pred.setdefault(call['name'], []).append(call['arguments'])
    for call in gold:
        grouped_gold.setdefault(call['name'], []).append(call['arguments'])
    total = 0.0
    matched = 0
    for name, gold_args in grouped_gold.items():
        score, count = _best_assignment(grouped_pred.get(name, []), gold_args)
        total += score
        matched += count
    if matched == 0:
        return 0.0
    return total / matched


def _zero(reason: str) -> dict[str, Any]:
    return {
        'reward_shaped': 0.0,
        'exact': False,
        'valid': False,
        'name_f1': 0.0,
        'arg_acc': 0.0,
        'error': reason,
        'reason': reason,
    }


def score_details(
    text: str,
    gold_calls: Any,
    tools: Any,
    *,
    truncated: bool,
) -> dict[str, Any]:
    '''Score one completion. Shaped reward is 0.3 * name_f1 + 0.7 * arg_acc.'''
    if truncated:
        return _zero('truncated')
    content = text or ''
    error = markup_error(content)
    if error:
        return _zero(error)
    if not content.strip():
        return _zero('empty')
    parsed_tools = None if tools is None else _load_json_maybe(tools)
    if parsed_tools is not None and not isinstance(parsed_tools, list):
        parsed_tools = list(parsed_tools)
    predicted = normalize_calls(parse_qwen_calls(content, parsed_tools))
    gold = normalize_calls(gold_calls)
    if not gold:
        if predicted:
            return _zero('no_call_but_called')
        return {
            'reward_shaped': 1.0,
            'exact': True,
            'valid': True,
            'name_f1': 1.0,
            'arg_acc': 1.0,
            'error': None,
            'reason': 'no_call_ok',
        }
    if not predicted:
        return _zero('missing_call')
    f1 = name_f1(
        [call['name'] for call in predicted],
        [call['name'] for call in gold],
    )
    if f1 == 0.0:
        return _zero('no_name_match')
    accuracy = mean_arg_accuracy(predicted, gold)
    shaped = 0.3 * f1 + 0.7 * accuracy
    exact = f1 == 1.0 and accuracy == 1.0
    return {
        'reward_shaped': shaped,
        'exact': exact,
        'valid': True,
        'name_f1': f1,
        'arg_acc': accuracy,
        'error': None if exact else 'shaped',
        'reason': 'binary_full' if exact else 'shaped',
    }


def score_prediction(
    text: str,
    gold_calls: Any,
    tools: Any,
    *,
    truncated: bool,
    mode: str = 'shaped',
) -> float:
    details = score_details(text, gold_calls, tools, truncated=truncated)
    if mode == 'binary':
        return 1.0 if details['exact'] else 0.0
    if mode == 'shaped':
        return float(details['reward_shaped'])
    raise ValueError('unknown reward mode')
