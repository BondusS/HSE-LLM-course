'''Pinned model, dataset, and context for Homework 5.'''

from __future__ import annotations

from pathlib import Path

BASE_MODEL_ID = 'Qwen/Qwen3.5-2B'
BASE_REVISION = '15852e8c16360a2fea060d615a32b45270f8a8fc'
DATASET_ID = 'Team-ACE/ToolACE'
DATASET_SPLIT = 'train'
SEED = 42
VAL_FRACTION = 0.1
CONTEXT_LENGTH = 4096
MAX_COMPLETION_LENGTH = 512
MAX_PROMPT_LENGTH = CONTEXT_LENGTH - MAX_COMPLETION_LENGTH


def pinned_model_path(cache_dir: str | Path | None = None) -> str:
    '''Return the local snapshot of the revision the scorer pins.'''
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        BASE_MODEL_ID,
        revision=BASE_REVISION,
        cache_dir=None if cache_dir is None else str(cache_dir),
    )
    return str(snapshot)
