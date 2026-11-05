'''Shared protocol and the HomeWork4 run grid.

One full fine-tune and 16 LoRA runs. Every LoRA run except the two combinations
changes a single knob relative to ``lora_baseline``. The combinations keep
``alpha / r == 2``, the baseline scale, and change rank.
'''

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
RUNS_DIR = ROOT / 'outputs' / 'runs'
SMOKE_DIR = ROOT / 'outputs' / 'smoke'
EVAL_DIR = ROOT / 'outputs' / 'eval'
FIGURES_DIR = ROOT / 'figures'
MANUAL_PATH = ROOT / 'outputs' / 'manual.md'
MANIFEST_PATH = DATA_DIR / 'manifest.json'

MODEL_NAME = 'Qwen/Qwen2.5-1.5B-Instruct'
DATASET_ID = 'b-mc2/sql-create-context'
MMLU_DATASET = 'cais/mmlu'
MMLU_SUBJECTS = (
    'abstract_algebra',
    'formal_logic',
    'global_facts',
    'college_chemistry',
)
MMLU_PER_SUBJECT = 50

SEED = 42
N_TRAIN = 16_000
N_VALIDATION = 500
N_TEST = 500
MANUAL_N = 8
N_EXAMPLES = 3

EPOCHS = 2
MAX_LENGTH = 512
WARMUP_RATIO = 0.05
EFFECTIVE_BATCH = 16
FULL_LR = 2e-5
LORA_LR = 1e-4

ATTENTION_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
MLP_MODULES = ['gate_proj', 'up_proj', 'down_proj']
SMOKE_STEPS = 2
SMOKE_ROWS = 64
SMOKE_NAMES = ('full_ft', 'lora_baseline')


def _lora(name: str, factor: str, **overrides: object) -> dict:
    row = {
        'name': name,
        'method': 'lora',
        'factor': factor,
        'r': 16,
        'alpha': 32,
        'dropout': 0.05,
        'target_modules': list(ATTENTION_MODULES),
        'learning_rate': LORA_LR,
        'per_device_train_batch_size': 8,
        'per_device_eval_batch_size': 8,
        'gradient_accumulation_steps': 2,
        'gradient_checkpointing': False,
    }
    row.update(overrides)
    if row['target_modules'] is not None:
        row['target_modules'] = list(row['target_modules'])
    return row


EXPERIMENTS: list[dict] = [
    {
        'name': 'full_ft',
        'method': 'full',
        'factor': 'full',
        'r': None,
        'alpha': None,
        'dropout': None,
        'target_modules': None,
        'learning_rate': FULL_LR,
        'per_device_train_batch_size': 1,
        'per_device_eval_batch_size': 1,
        'gradient_accumulation_steps': 16,
        'gradient_checkpointing': True,
    },
    _lora('lora_baseline', 'baseline'),
    _lora('lora_r_4', 'r', r=4),
    _lora('lora_r_8', 'r', r=8),
    _lora('lora_r_32', 'r', r=32),
    _lora('lora_r_64', 'r', r=64),
    _lora('lora_alpha_8', 'alpha', alpha=8),
    _lora('lora_alpha_16', 'alpha', alpha=16),
    _lora('lora_alpha_64', 'alpha', alpha=64),
    _lora('lora_alpha_128', 'alpha', alpha=128),
    _lora('lora_dropout_0', 'dropout', dropout=0.0),
    _lora('lora_dropout_0_1', 'dropout', dropout=0.1),
    _lora('lora_dropout_0_2', 'dropout', dropout=0.2),
    _lora('lora_targets_qv', 'target_modules', target_modules=['q_proj', 'v_proj']),
    _lora(
        'lora_targets_attn_mlp',
        'target_modules',
        target_modules=ATTENTION_MODULES + MLP_MODULES,
    ),
    _lora('lora_r8_alpha16', 'combination', r=8, alpha=16),
    _lora('lora_r32_alpha64', 'combination', r=32, alpha=64),
]

BY_NAME = {experiment['name']: experiment for experiment in EXPERIMENTS}


def _signature(experiment: dict) -> tuple:
    modules = experiment['target_modules'] or []
    return (experiment['r'], experiment['alpha'], experiment['dropout'], tuple(modules))


def _self_check() -> None:
    names = [experiment['name'] for experiment in EXPERIMENTS]
    if len(names) != len(set(names)):
        raise SystemExit('duplicate experiment name')
    if len(EXPERIMENTS) != 17:
        raise SystemExit(f'expected 17 runs, found {len(EXPERIMENTS)}')
    factors: dict[str, int] = {}
    for experiment in EXPERIMENTS:
        factors[experiment['factor']] = factors.get(experiment['factor'], 0) + 1
        batch = experiment['per_device_train_batch_size'] * experiment['gradient_accumulation_steps']
        if batch != EFFECTIVE_BATCH:
            raise SystemExit(
                f"{experiment['name']} effective batch is {batch}, not {EFFECTIVE_BATCH}"
            )
    expected = {
        'full': 1,
        'baseline': 1,
        'r': 4,
        'alpha': 4,
        'dropout': 3,
        'target_modules': 2,
        'combination': 2,
    }
    if factors != expected:
        raise SystemExit(f'unexpected factor counts: {factors}')

    baseline = BY_NAME['lora_baseline']
    for experiment in EXPERIMENTS:
        if experiment['method'] != 'lora' or experiment['name'] == 'lora_baseline':
            continue
        diffs = sum(left != right for left, right in zip(_signature(experiment), _signature(baseline)))
        if experiment['factor'] == 'combination':
            if diffs != 2:
                raise SystemExit(f"{experiment['name']} should change rank and alpha only")
            if experiment['alpha'] * baseline['r'] != experiment['r'] * baseline['alpha']:
                raise SystemExit(f"{experiment['name']} does not keep alpha/r")
        elif diffs != 1:
            raise SystemExit(
                f"{experiment['name']} should change exactly one knob, changed {diffs}"
            )

    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    required = [
        MODEL_NAME,
        DATASET_ID,
        '2e-5',
        '1e-4',
        'q_proj',
        'gate_proj',
        'abstract_algebra',
    ]
    missing = [needle for needle in required if needle not in readme]
    missing.extend(name for name in names if f'| {name} |' not in readme)
    if missing:
        raise SystemExit('README is missing: ' + ', '.join(missing))
    print('experiments ok')
    print(f'{len(EXPERIMENTS)} runs, effective batch {EFFECTIVE_BATCH}')


if __name__ == '__main__':
    _self_check()
