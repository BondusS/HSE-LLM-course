'''GRPO / Dr. GRPO on ToolACE. Downloads and trains only when executed.'''

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import random
import typing
from pathlib import Path
from typing import Any

from constants import (
    BASE_MODEL_ID,
    BASE_REVISION,
    CONTEXT_LENGTH,
    SEED,
    pinned_model_path,
)
from parse_calls import calls_to_xml
from prepare_data import percentile_summary
from reward import score_details

ROOT = Path(__file__).resolve().parent


def locate(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    rooted = ROOT / path
    if rooted.is_file():
        return rooted
    raise SystemExit('file not found: ' + path)


def resolve_dir(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return ROOT / candidate


def load_config(path: Path) -> dict[str, Any]:
    cfg = json.loads(path.read_text(encoding='utf-8'))
    required = (
        'model_id', 'revision', 'seed', 'data_dir', 'output_dir', 'lora_r',
        'lora_alpha', 'lora_dropout', 'learning_rate', 'num_generations',
        'per_device_train_batch_size', 'gradient_accumulation_steps',
        'max_completion_length', 'temperature', 'beta', 'max_steps', 'save_steps',
        'eval_steps', 'eval_prompts', 'use_vllm', 'vllm_mode',
        'vllm_gpu_memory_utilization', 'reward_mode', 'loss_variant',
    )
    missing = [key for key in required if key not in cfg]
    if missing:
        raise SystemExit('config missing keys: ' + ', '.join(missing))
    if cfg['model_id'] != BASE_MODEL_ID or cfg['revision'] != BASE_REVISION:
        raise SystemExit('config model/revision must match the scorer pin')
    if cfg['loss_variant'] not in {'grpo', 'dr_grpo'}:
        raise SystemExit('loss_variant must be grpo or dr_grpo')
    if cfg['reward_mode'] not in {'shaped', 'binary'}:
        raise SystemExit('reward_mode must be shaped or binary')
    if int(cfg['seed']) != SEED:
        raise SystemExit('seed must be 42')
    batch = int(cfg['per_device_train_batch_size']) * int(cfg['gradient_accumulation_steps'])
    if batch % int(cfg['num_generations']) != 0:
        raise SystemExit('effective batch is not divisible by num_generations')
    return cfg


def literal_options(annotation: Any) -> list[Any] | None:
    origin = typing.get_origin(annotation)
    if origin is typing.Literal:
        return list(typing.get_args(annotation))
    found: list[Any] = []
    for arg in typing.get_args(annotation):
        nested = literal_options(arg)
        if nested:
            found.extend(nested)
    return found or None


def field_annotation(cls: type, field: dataclasses.Field[Any]) -> Any:
    try:
        hints = typing.get_type_hints(cls)
    except Exception:
        return field.type
    return hints.get(field.name, field.type)


def require_value(cls: type, fields: dict[str, dataclasses.Field[Any]], name: str, value: Any) -> None:
    if name not in fields:
        raise SystemExit('GRPOConfig has no %s. Fields: %s' % (name, ', '.join(sorted(fields))))
    options = literal_options(field_annotation(cls, fields[name]))
    if options is not None and value not in options:
        raise SystemExit('%s=%r is not allowed. Allowed: %s' % (name, value, options))


def build_grpo_kwargs(cfg: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    from trl import GRPOConfig

    fields = {field.name: field for field in dataclasses.fields(GRPOConfig)}
    loss_name = 'grpo' if cfg['loss_variant'] == 'grpo' else 'dr_grpo'
    require_value(GRPOConfig, fields, 'loss_type', loss_name)
    kwargs: dict[str, Any] = {'loss_type': loss_name}
    if cfg['loss_variant'] == 'dr_grpo':
        if 'scale_rewards' not in fields:
            raise SystemExit('GRPOConfig has no scale_rewards; refusing to train Dr. GRPO as scaled GRPO')
        options = literal_options(field_annotation(GRPOConfig, fields['scale_rewards']))
        kwargs['scale_rewards'] = 'none' if options is None or 'none' in options else False
        require_value(GRPOConfig, fields, 'scale_rewards', kwargs['scale_rewards'])
    max_completion = int(cfg['max_completion_length'])
    max_prompt = CONTEXT_LENGTH - max_completion
    assignments = {
        'output_dir': str(output_dir),
        'learning_rate': float(cfg['learning_rate']),
        'per_device_train_batch_size': int(cfg['per_device_train_batch_size']),
        'gradient_accumulation_steps': int(cfg['gradient_accumulation_steps']),
        'num_generations': int(cfg['num_generations']),
        'max_completion_length': max_completion,
        'max_prompt_length': max_prompt,
        'temperature': float(cfg['temperature']),
        'beta': float(cfg['beta']),
        'max_steps': int(cfg['max_steps']),
        'save_steps': int(cfg['save_steps']),
        'eval_steps': int(cfg['eval_steps']),
        'logging_steps': min(10, int(cfg['max_steps'])),
        'bf16': True,
        'fp16': False,
        'gradient_checkpointing': True,
        'remove_unused_columns': False,
        'dataloader_num_workers': 0,
        'seed': SEED,
        'report_to': 'none',
        'use_vllm': bool(cfg['use_vllm']),
        'vllm_mode': cfg['vllm_mode'],
        'vllm_gpu_memory_utilization': float(cfg['vllm_gpu_memory_utilization']),
        'vllm_max_model_length': CONTEXT_LENGTH,
        'num_generations_eval': int(cfg['num_generations']),
    }
    critical = (
        'output_dir', 'learning_rate', 'per_device_train_batch_size',
        'gradient_accumulation_steps', 'num_generations', 'max_completion_length',
        'beta', 'max_steps', 'bf16', 'remove_unused_columns',
        'seed', 'use_vllm', 'vllm_mode', 'vllm_gpu_memory_utilization',
    )
    for name, value in assignments.items():
        if name not in fields:
            if name in critical:
                raise SystemExit('GRPOConfig has no required field ' + name)
            continue
        require_value(GRPOConfig, fields, name, value)
        kwargs[name] = value
    if 'eval_strategy' in fields:
        kwargs['eval_strategy'] = 'steps'
    elif 'evaluation_strategy' in fields:
        kwargs['evaluation_strategy'] = 'steps'
    else:
        raise SystemExit('GRPOConfig has neither eval_strategy nor evaluation_strategy')
    if 'save_strategy' in fields:
        kwargs['save_strategy'] = 'steps'
    return kwargs


def content_to_str(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(str(part.get('text') or ''))
        return ''.join(parts)
    return '' if content is None else str(content)


def calls_from_message(message: dict[str, Any]) -> str:
    calls = []
    for call in message.get('tool_calls') or []:
        function = call.get('function') or {}
        arguments = function.get('arguments') or {}
        if isinstance(arguments, str):
            arguments = json.loads(arguments) if arguments.strip() else {}
        calls.append({'name': function.get('name'), 'arguments': arguments})
    return calls_to_xml(calls) if calls else ''


def completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    messages = completion if isinstance(completion, list) else [completion]
    if messages and isinstance(messages[0], dict):
        for message in reversed(messages):
            if not isinstance(message, dict) or message.get('role') not in {None, 'assistant'}:
                continue
            text = content_to_str(message.get('content'))
            if text.strip():
                return text
            rebuilt = calls_from_message(message)
            if rebuilt:
                return rebuilt
        return ''
    return ''.join(str(part) for part in messages)


def render_messages(messages: list[dict[str, Any]], structured: bool) -> list[dict[str, Any]]:
    if structured:
        return messages
    rendered = []
    for message in messages:
        if message.get('role') == 'assistant' and message.get('tool_calls'):
            rendered.append({'role': 'assistant', 'content': calls_from_message(message)})
        else:
            rendered.append({key: value for key, value in message.items() if key != 'tool_calls'})
    return rendered


def apply_template(tokenizer: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]], tokenize: bool) -> Any:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=tokenize,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
    except TypeError as exc:
        if 'enable_thinking' in str(exc) or 'return_dict' in str(exc):
            raise SystemExit(
                'apply_chat_template rejected enable_thinking=False; the prompt would not match evaluate.py'
            ) from exc
        raise


def choose_structured(tokenizer: Any) -> bool:
    tools = [{
        'type': 'function',
        'function': {
            'name': 'get_weather',
            'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}},
        },
    }]
    messages = [
        {'role': 'user', 'content': 'weather in NY?'},
        {
            'role': 'assistant',
            'content': '',
            'tool_calls': [{
                'id': 'call_probe',
                'type': 'function',
                'function': {'name': 'get_weather', 'arguments': '{"city": "NY"}'},
            }],
        },
    ]
    try:
        structured_text = apply_template(tokenizer, messages, tools, False)
    except TypeError:
        print('structured tool history rejected by chat template; using XML', flush=True)
        structured_text = ''
    if '<function=' in structured_text:
        assert_roundtrip(tokenizer, messages, tools, True)
        return True
    xml_text = apply_template(tokenizer, render_messages(messages, False), tools, False)
    if '<function=' not in xml_text:
        raise SystemExit('neither structured tool_calls nor XML history rendered <function=>')
    assert_roundtrip(tokenizer, messages, tools, False)
    return False


def assert_roundtrip(tokenizer: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]], structured: bool) -> None:
    rendered = render_messages(messages, structured)
    template_ids = list(apply_template(tokenizer, rendered, tools, True))
    text = apply_template(tokenizer, rendered, tools, False)
    string_ids = list(tokenizer(text, add_special_tokens=False)['input_ids'])
    if template_ids != string_ids:
        raise SystemExit(
            'chat template roundtrip mismatch (%s template ids vs %s string ids)'
            % (len(template_ids), len(string_ids))
        )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def build_reward(log_path: Path, mode: str, max_completion: int, pad_id: int | None) -> Any:
    log_path.write_text('', encoding='utf-8')
    printed = {'done': False}

    def reward_func(prompts: list[Any], completions: list[Any], completion_ids: Any = None, trainer_state: Any = None, gold_calls: list[Any] | None = None, tools: list[Any] | None = None, **kwargs: Any) -> list[float]:
        del prompts
        step = int(getattr(trainer_state, 'global_step', 0) or 0)
        scores: list[float] = []
        with log_path.open('a', encoding='utf-8') as handle:
            for index, completion in enumerate(completions):
                text = completion_text(completion)
                reason = finish_reason(kwargs, index)
                truncated = reason in {'length', 'max_tokens'} or completion_too_long(
                    completion_ids, index, max_completion, pad_id
                )
                gold = None if gold_calls is None else gold_calls[index]
                tool = None if tools is None else tools[index]
                details = score_details(text, gold, tool, truncated=truncated)
                if mode == 'binary':
                    score = 1.0 if details['exact'] else 0.0
                    label = 'binary_full' if details['exact'] else (
                        'binary_zero' if details['reason'] in {'shaped', 'binary_full'} else details['reason']
                    )
                else:
                    score = float(details['reward_shaped'])
                    label = details['reason'] or 'shaped'
                scores.append(float(score))
                handle.write(json.dumps(
                    {'step': step, 'score': score, 'reason': label},
                    ensure_ascii=False,
                ) + '\n')
                if step == 0 and not printed['done']:
                    print(text[:800], flush=True)
                    printed['done'] = True
        try:
            log_metric = kwargs.get('log_metric')
            if callable(log_metric) and scores:
                log_metric('reward', sum(scores) / len(scores))
        except Exception:
            pass
        return scores

    return reward_func


def finish_reason(kwargs: dict[str, Any], index: int) -> Any:
    for key in ('finish_reasons', 'finish_reason', 'completion_finish_reasons'):
        value = kwargs.get(key)
        if isinstance(value, list) and index < len(value):
            return value[index]
        if isinstance(value, str):
            return value
    return None


def completion_too_long(completion_ids: Any, index: int, max_completion: int, pad_id: int | None) -> bool:
    if completion_ids is None:
        return False
    ids = completion_ids[index]
    if hasattr(ids, 'tolist'):
        ids = ids.tolist()
    ids = list(ids)
    while ids and pad_id is not None and ids[-1] == pad_id:
        ids.pop()
    return len(ids) >= max_completion


def build_lora(cfg: dict[str, Any]) -> Any:
    from peft import LoraConfig, TaskType

    kwargs = dict(
        r=int(cfg['lora_r']),
        lora_alpha=int(cfg['lora_alpha']),
        lora_dropout=float(cfg['lora_dropout']),
        bias='none',
        task_type=TaskType.CAUSAL_LM,
        target_modules='all-linear',
    )
    try:
        return LoraConfig(exclude_modules='visual|vision_tower|vision_model', **kwargs)
    except TypeError:
        print('warning: LoraConfig rejected exclude_modules; vision modules are not excluded', flush=True)
        return LoraConfig(**kwargs)


def trainer_kwargs(model_path: str, tokenizer: Any, reward_fn: Any, grpo_config: Any, train_ds: Any, eval_ds: Any, lora: Any) -> dict[str, Any]:
    import torch
    from trl import GRPOTrainer

    params = set(inspect.signature(GRPOTrainer.__init__).parameters)
    for name in ('reward_funcs', 'peft_config'):
        if name not in params:
            raise SystemExit('GRPOTrainer.__init__ has no ' + name)
    if 'processing_class' in params:
        processor_key = 'processing_class'
    elif 'tokenizer' in params:
        processor_key = 'tokenizer'
    else:
        raise SystemExit('GRPOTrainer.__init__ has neither processing_class nor tokenizer')
    init = {'torch_dtype': torch.bfloat16, 'low_cpu_mem_usage': True}
    kwargs: dict[str, Any] = {
        'reward_funcs': reward_fn,
        'args': grpo_config,
        'train_dataset': train_ds,
        'eval_dataset': eval_ds,
        'peft_config': lora,
        processor_key: tokenizer,
    }
    if 'model_init_kwargs' in params:
        kwargs['model'] = model_path
        kwargs['model_init_kwargs'] = init
        return kwargs
    from transformers import AutoModelForImageTextToText

    kwargs['model'] = AutoModelForImageTextToText.from_pretrained(model_path, **init)
    return kwargs


def write_best_checkpoint(output_dir: Path, trainer: Any) -> None:
    rows: list[dict[str, Any]] = []
    state = getattr(trainer, 'state', None)
    if state is not None and getattr(state, 'log_history', None):
        rows.extend(state.log_history)
    paths = [output_dir / 'trainer_state.json']
    paths.extend(output_dir.glob('checkpoint-*/trainer_state.json'))
    for path in paths:
        if path.is_file():
            rows.extend(json.loads(path.read_text(encoding='utf-8')).get('log_history') or [])
    best: tuple[float, int, str] | None = None
    for row in rows:
        step = row.get('step')
        if not isinstance(step, int):
            continue
        found = []
        for key, value in row.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            lowered = key.lower()
            if 'eval' in lowered and 'reward' in lowered and 'std' not in lowered:
                found.append((key, float(value)))
        means = [item for item in found if 'mean' in item[0].lower()]
        for key, value in means or found:
            if best is None or value > best[0]:
                best = (value, step, key)
    checkpoints = [
        path for path in output_dir.glob('checkpoint-*')
        if path.is_dir() and path.name.split('-')[-1].isdigit()
    ]
    checkpoints.sort(key=lambda path: int(path.name.split('-')[-1]))
    if best is not None and (output_dir / ('checkpoint-%s' % best[1])).is_dir():
        record: dict[str, Any] = {
            'path': 'checkpoint-%s' % best[1],
            'metric': best[2],
            'value': best[0],
            'reason': 'best eval reward',
        }
    elif checkpoints:
        record = {
            'path': checkpoints[-1].name,
            'metric': None if best is None else best[2],
            'value': None if best is None else best[0],
            'reason': 'no eval reward' if best is None else 'best checkpoint directory missing',
        }
    else:
        record = {'path': None, 'metric': None, 'value': None, 'reason': 'no checkpoints'}
    (output_dir / 'best_checkpoint.json').write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print('best checkpoint', record, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output-dir')
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--eval-steps', type=int)
    parser.add_argument('--max-train-examples', type=int)
    parser.add_argument('--max-eval-examples', type=int)
    args = parser.parse_args()
    cfg = load_config(locate(args.config))
    if args.output_dir:
        cfg['output_dir'] = args.output_dir
    if args.max_steps is not None:
        cfg['max_steps'] = args.max_steps
    if args.eval_steps is not None:
        cfg['eval_steps'] = args.eval_steps
    output_dir = resolve_dir(cfg['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = resolve_dir(cfg['data_dir'])
    train_path = data_dir / 'train.jsonl'
    val_path = data_dir / 'val.jsonl'
    if not train_path.is_file() or not val_path.is_file():
        raise SystemExit('missing data jsonl; run prepare_data.py first')
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    model_path = pinned_model_path()
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    structured = choose_structured(tokenizer)
    max_prompt = CONTEXT_LENGTH - int(cfg['max_completion_length'])
    kept_rows = []
    lengths: list[int] = []
    dropped_long = 0
    dropped_render = 0
    checked_roundtrip = False
    for row in read_jsonl(train_path):
        try:
            prompt = apply_template(
                tokenizer,
                render_messages(row['messages'], structured),
                row['tools'],
                False,
            )
            length = len(tokenizer(prompt, add_special_tokens=False)['input_ids'])
        except SystemExit:
            raise
        except Exception as exc:
            dropped_render += 1
            if dropped_render == 1:
                print('first render error:', exc, flush=True)
            continue
        if length > max_prompt:
            dropped_long += 1
            continue
        if not checked_roundtrip:
            assert_roundtrip(tokenizer, row['messages'], row['tools'], structured)
            checked_roundtrip = True
        kept_rows.append({
            'prompt': prompt,
            'gold_calls': json.dumps(row['gold_calls'], ensure_ascii=False),
            'tools': json.dumps(row['tools'], ensure_ascii=False),
            'length': length,
        })
        lengths.append(length)
    print('kept', len(kept_rows), 'dropped_long', dropped_long, 'dropped_render', dropped_render, flush=True)
    if not kept_rows:
        raise SystemExit('no training prompts left after filtering')
    if args.max_train_examples is None:
        (data_dir / 'token_stats.json').write_text(json.dumps({
            'kept': len(kept_rows),
            'dropped_too_long': dropped_long,
            'dropped_render_error': dropped_render,
            'max_prompt_length': max_prompt,
            'prompt_tokens': percentile_summary(lengths),
        }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    else:
        kept_rows = kept_rows[:args.max_train_examples]
    val_rows = read_jsonl(val_path)
    order = list(range(len(val_rows)))
    random.Random(SEED).shuffle(order)
    take = int(cfg['eval_prompts'])
    if args.max_eval_examples is not None:
        take = min(take, args.max_eval_examples)
    eval_rows = []
    for index in order:
        row = val_rows[index]
        try:
            prompt = apply_template(
                tokenizer, render_messages(row['messages'], structured), row['tools'], False,
            )
        except SystemExit:
            raise
        except Exception:
            continue
        if len(tokenizer(prompt, add_special_tokens=False)['input_ids']) > max_prompt:
            continue
        eval_rows.append({
            'prompt': prompt,
            'gold_calls': json.dumps(row['gold_calls'], ensure_ascii=False),
            'tools': json.dumps(row['tools'], ensure_ascii=False),
        })
        if len(eval_rows) >= take:
            break
    if not eval_rows:
        raise SystemExit('no eval prompts left after filtering')
    from datasets import Dataset

    def pack(rows: list[dict[str, Any]]) -> Any:
        return Dataset.from_list([
            {'prompt': row['prompt'], 'gold_calls': row['gold_calls'], 'tools': row['tools']}
            for row in rows
        ])

    grpo_kwargs = build_grpo_kwargs(cfg, output_dir)
    (output_dir / 'run_config.json').write_text(json.dumps({
        **cfg, 'structured_tool_calls': structured, 'model_path': model_path,
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output_dir / 'resolved_grpo.json').write_text(
        json.dumps(grpo_kwargs, ensure_ascii=False, indent=2, default=str) + '\n',
        encoding='utf-8',
    )
    reward_fn = build_reward(
        output_dir / 'reward_log.jsonl',
        cfg['reward_mode'],
        int(cfg['max_completion_length']),
        tokenizer.pad_token_id,
    )
    try:
        grpo_config = GRPOConfig(**grpo_kwargs)
    except (TypeError, ValueError) as exc:
        raise SystemExit('GRPOConfig rejected the arguments: %s' % exc) from exc
    lora = build_lora(cfg)
    trainer = GRPOTrainer(**trainer_kwargs(
        model_path, tokenizer, reward_fn, grpo_config, pack(kept_rows), pack(eval_rows), lora,
    ))
    trainer.train()
    write_best_checkpoint(output_dir, trainer)


if __name__ == '__main__':
    main()
