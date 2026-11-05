"""Greedy evaluation for the base model and every successful run.

Prompts come from the frozen jsonl messages. The tokenizer is the original
Instruct tokenizer: generation tags must not change rendered text, and scoring
uses one template for every model.
"""

from __future__ import annotations

import argparse
import gc
import json
import traceback
from pathlib import Path

from experiments import (
    BY_NAME,
    DATA_DIR,
    EVAL_DIR,
    EXPERIMENTS,
    MANIFEST_PATH,
    MANUAL_PATH,
    MAX_LENGTH,
    MODEL_NAME,
    RUNS_DIR,
)
from formatting import prompt_only
from metrics import parse_mmlu_letter, score_mmlu, score_sql

SQL_NEW_TOKENS = 128
MMLU_NEW_TOKENS = 16


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def load_summary(name: str) -> dict | None:
    path = RUNS_DIR / name / "summary.json"
    if not path.exists():
        return None
    return read_json(path)


def fence(text: str) -> str:
    body = (text or "").replace("```", "'''")
    return "```\n" + body + "\n```\n"


def generate_chunk(model, tokenizer, prompts: list[list[dict]], max_new_tokens: int, eos_id: int) -> list[str]:
    import torch

    encoded = tokenizer.apply_chat_template(
        prompts,
        tokenize=True,
        add_generation_prompt=True,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
        return_dict=True,
    )
    encoded = {key: value.to(model.device) for key, value in encoded.items() if hasattr(value, "to")}
    prompt_width = encoded["input_ids"].shape[-1]
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    texts = []
    for row in generated:
        texts.append(tokenizer.decode(row[prompt_width:], skip_special_tokens=True).strip())
    return texts


def generate_texts(model, tokenizer, prompts: list[list[dict]], max_new_tokens: int, batch_size: int) -> list[str]:
    import torch

    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos_id is None or eos_id == getattr(tokenizer, "unk_token_id", None):
        eos_id = tokenizer.eos_token_id
    outputs: list[str] = []
    index = 0
    while index < len(prompts):
        size = min(batch_size, len(prompts) - index)
        chunk = prompts[index:index + size]
        try:
            outputs.extend(generate_chunk(model, tokenizer, chunk, max_new_tokens, eos_id))
            index += size
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or size == 1:
                raise
            print(f"OOM at batch {size}, retrying one row at a time", flush=True)
            torch.cuda.empty_cache()
            batch_size = 1
    return outputs


def load_model(name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    kwargs = {"dtype": torch.bfloat16, "attn_implementation": "sdpa"}
    if name == "base":
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **kwargs)
    else:
        method = BY_NAME[name]["method"]
        if method == "full":
            model = AutoModelForCausalLM.from_pretrained(RUNS_DIR / name, **kwargs)
        else:
            from peft import PeftModel

            base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **kwargs)
            model = PeftModel.from_pretrained(base, RUNS_DIR / name).merge_and_unload()
    model.config.use_cache = True
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.do_sample = False
    model.to("cuda")
    model.eval()
    return model, tokenizer


def release(model) -> None:
    import torch

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def score_model(name: str, test_rows: list[dict], mmlu_rows: list[dict], batch_size: int) -> None:
    destination = EVAL_DIR / name
    print(f"eval {name}", flush=True)
    model, tokenizer = load_model(name)
    try:
        sql_prompts = [prompt_only(row["messages"]) for row in test_rows]
        sql_predictions = generate_texts(model, tokenizer, sql_prompts, SQL_NEW_TOKENS, batch_size)
        mmlu_prompts = [row["messages"] for row in mmlu_rows]
        mmlu_predictions = generate_texts(model, tokenizer, mmlu_prompts, MMLU_NEW_TOKENS, batch_size)
    finally:
        release(model)

    sql_records = []
    for row, prediction in zip(test_rows, sql_predictions):
        sql_records.append({
            "row_id": row["row_id"],
            "question": row["question"],
            "context": row["context"],
            "answer": row["answer"],
            "prediction": prediction,
        })
    mmlu_records = []
    for row, prediction in zip(mmlu_rows, mmlu_predictions):
        mmlu_records.append({
            "row_id": row["row_id"],
            "subject": row["subject"],
            "answer_letter": row["answer_letter"],
            "prediction": prediction,
            "parsed": parse_mmlu_letter(prediction),
        })
    write_jsonl(destination / "sql.jsonl", sql_records)
    write_jsonl(destination / "mmlu.jsonl", mmlu_records)
    by_subject = {}
    subjects = []
    for row in mmlu_records:
        if row["subject"] not in subjects:
            subjects.append(row["subject"])
    for subject in subjects:
        group = [row for row in mmlu_records if row["subject"] == subject]
        by_subject[subject] = score_mmlu(
            [row["answer_letter"] for row in group],
            [row["prediction"] for row in group],
        )
    manifest = read_json(MANIFEST_PATH)
    manual_ids = set(manifest.get("manual_test_indices") or [])
    manual = [row for row in sql_records if row["row_id"] in manual_ids]
    metrics = {
        "name": name,
        "sql": score_sql([row["answer"] for row in sql_records], [row["prediction"] for row in sql_records]),
        "mmlu": score_mmlu(
            [row["answer_letter"] for row in mmlu_records],
            [row["prediction"] for row in mmlu_records],
        ),
        "mmlu_by_subject": by_subject,
        "manual": manual,
        "batch_size": batch_size,
        "sql_max_new_tokens": SQL_NEW_TOKENS,
        "mmlu_max_new_tokens": MMLU_NEW_TOKENS,
        "do_sample": False,
    }
    write_json(destination / "metrics.json", metrics)
    sql = metrics["sql"]
    mmlu = metrics["mmlu"]
    print(
        f"{name}: exact={sql['exact_match']:.3f} f1={sql['token_f1']:.3f} "
        f"mmlu={mmlu['mmlu_accuracy']:.3f}",
        flush=True,
    )


def write_manual() -> None:
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"missing {MANIFEST_PATH}. Run prepare_data.py first.")
    manifest = read_json(MANIFEST_PATH)
    test_rows = read_jsonl(DATA_DIR / "test.jsonl")
    indices = manifest.get("manual_test_indices") or []
    chosen = [test_rows[index] for index in indices]
    loaded = {}
    missing = []
    for name in ("base", "full_ft", "lora_baseline"):
        path = EVAL_DIR / name / "sql.jsonl"
        if not path.exists():
            missing.append(name)
            continue
        by_id = {row["row_id"]: row["prediction"] for row in read_jsonl(path)}
        loaded[name] = by_id
    lines = [
        "# Ручная проверка",
        "",
        "Одинаковые 8 тестовых примеров для base, full FT и baseline LoRA.",
        "Качественный разбор пишется в README после просмотра этих ответов.",
        "",
    ]
    if missing:
        lines.append("Нет предсказаний: " + ", ".join(missing) + ".")
        lines.append("")
    for number, row in enumerate(chosen, start=1):
        lines.append(f"## {number}. row {row['row_id']}")
        lines.append("")
        lines.append("**Вопрос**")
        lines.append("")
        lines.append(row["question"])
        lines.append("")
        lines.append("**Схема**")
        lines.append("")
        lines.append(fence(row["context"]))
        lines.append("**Эталон**")
        lines.append("")
        lines.append(fence(row["answer"]))
        for name in ("base", "full_ft", "lora_baseline"):
            lines.append(f"**{name}**")
            lines.append("")
            prediction = loaded.get(name, {}).get(row["row_id"])
            lines.append(fence(prediction if prediction is not None else "нет прогона"))
    MANUAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANUAL_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {MANUAL_PATH}", flush=True)


def names_to_score(only: list[str] | None, score_all: bool) -> list[str]:
    if only:
        unknown = [name for name in only if name != "base" and name not in BY_NAME]
        if unknown:
            raise SystemExit("unknown experiment: " + ", ".join(unknown))
        return list(only)
    if not score_all:
        raise SystemExit("pass --all or --name")
    names = ["base"]
    for experiment in EXPERIMENTS:
        summary = load_summary(experiment["name"])
        if summary and summary.get("status") == "ok" and not summary.get("smoke"):
            names.append(experiment["name"])
        else:
            print(f"skip {experiment['name']}: training did not finish", flush=True)
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HomeWork4 models")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--name", action="append", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--manual-only", action="store_true")
    args = parser.parse_args()
    if args.manual_only:
        write_manual()
        return
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"missing {MANIFEST_PATH}. Run prepare_data.py first.")
    test_rows = read_jsonl(DATA_DIR / "test.jsonl")
    mmlu_rows = read_jsonl(DATA_DIR / "mmlu.jsonl")
    failures = 0
    for name in names_to_score(args.name, args.all):
        metrics_path = EVAL_DIR / name / "metrics.json"
        if metrics_path.exists() and not args.force:
            print(f"skip {name}: metrics.json already exists", flush=True)
            continue
        if name != "base":
            summary = load_summary(name)
            if not summary or summary.get("status") != "ok":
                print(f"skip {name}: training did not finish", flush=True)
                continue
        try:
            score_model(name, test_rows, mmlu_rows, args.batch_size)
        except Exception:
            failures += 1
            destination = EVAL_DIR / name
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            print(f"FAILED eval {name}", flush=True)
            print(traceback.format_exc(), flush=True)
    try:
        write_manual()
    except Exception:
        failures += 1
        print(traceback.format_exc(), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
