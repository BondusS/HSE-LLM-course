'''Merge the selected LoRA checkpoint into full HF weights.'''

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from constants import BASE_MODEL_ID, BASE_REVISION, pinned_model_path

ROOT = Path(__file__).resolve().parent


def resolve_dir(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def checkpoint_sort(path: Path) -> int:
    suffix = path.name.split('-')[-1]
    return int(suffix) if suffix.isdigit() else -1


def find_adapter(run_dir: Path) -> Path:
    note_path = run_dir / 'best_checkpoint.json'
    if note_path.is_file():
        note = json.loads(note_path.read_text(encoding='utf-8'))
        rel = note.get('path')
        if rel:
            candidate = run_dir / rel
            if (candidate / 'adapter_config.json').is_file():
                return candidate
    if (run_dir / 'adapter_config.json').is_file():
        return run_dir
    found = [
        path for path in run_dir.glob('checkpoint-*')
        if (path / 'adapter_config.json').is_file()
    ]
    if not found:
        raise SystemExit('no adapter_config.json under ' + str(run_dir))
    found.sort(key=checkpoint_sort)
    return found[-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--output')
    args = parser.parse_args()
    run_dir = resolve_dir(args.run_dir)
    output = resolve_dir(args.output) if args.output else ROOT / 'checkpoints' / run_dir.name
    adapter = find_adapter(run_dir)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    base = pinned_model_path()
    model = AutoModelForImageTextToText.from_pretrained(
        base,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map='cpu',
    )
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output, safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(output)
    note: dict[str, Any] = {
        'base_model': BASE_MODEL_ID,
        'base_revision': BASE_REVISION,
        'adapter': str(adapter),
    }
    (output / 'merge_note.json').write_text(
        json.dumps(note, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print('merged', adapter, '->', output, flush=True)


if __name__ == '__main__':
    main()
