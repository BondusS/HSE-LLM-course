"""Freeze the SQL split and the MMLU slice used by every run.

The manifest is written only after the assistant mask check succeeds, so a
broken chat template cannot look like a finished dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random

from experiments import (
    DATASET_ID,
    DATA_DIR,
    MANUAL_N,
    MANIFEST_PATH,
    MAX_LENGTH,
    MMLU_DATASET,
    MMLU_PER_SUBJECT,
    MMLU_SUBJECTS,
    MODEL_NAME,
    N_EXAMPLES,
    N_TEST,
    N_TRAIN,
    N_VALIDATION,
    SEED,
)
from formatting import assert_assistant_mask, build_messages, mmlu_messages

NL = bytes([10])


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path, rows: list[dict]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def nonempty(row: dict) -> bool:
    return all(str(row.get(key) or "").strip() for key in ("question", "context", "answer"))


def sql_record(row_id: int, split: str, row: dict) -> dict:
    question = str(row["question"]).strip()
    context = str(row["context"]).strip()
    answer = str(row["answer"]).strip()
    return {
        "row_id": row_id,
        "split": split,
        "source_index": int(row["source_index"]),
        "question": question,
        "context": context,
        "answer": answer,
        "messages": build_messages(question, context, answer),
    }


def letter_of(value) -> str:
    if isinstance(value, str) and value.strip().upper() in {"A", "B", "C", "D"}:
        return value.strip().upper()
    return "ABCD"[int(value)]


def n_tokens(tokenizer, messages: list[dict]) -> int:
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if isinstance(encoded, dict):
        encoded = encoded["input_ids"]
    elif hasattr(encoded, "input_ids"):
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return len(encoded)


def percentile(values: list[int], q: float) -> int:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[index]


def dataset_revision(repo_id: str) -> str | None:
    try:
        from huggingface_hub import dataset_info

        return dataset_info(repo_id).sha
    except Exception as exc:
        print(f"WARNING: no revision for {repo_id}: {exc}", flush=True)
        return None


def load_sql_rows() -> tuple[list[dict], int]:
    from datasets import load_dataset

    dataset = load_dataset(DATASET_ID, split="train")
    missing = [name for name in ("question", "context", "answer") if name not in dataset.column_names]
    if missing:
        raise SystemExit(f"{DATASET_ID} is missing columns: {missing}")
    kept = []
    for index, row in enumerate(dataset):
        if nonempty(row):
            item = dict(row)
            item["source_index"] = index
            kept.append(item)
    need = N_TRAIN + N_VALIDATION + N_TEST
    if len(kept) < need:
        raise SystemExit(f"only {len(kept)} nonempty rows, need {need}")
    return kept, len(dataset)


def load_mmlu_rows() -> list[dict]:
    from datasets import load_dataset

    rows = []
    for subject in MMLU_SUBJECTS:
        dataset = load_dataset(MMLU_DATASET, subject, split="test")
        if len(dataset) < MMLU_PER_SUBJECT:
            raise SystemExit(f"{subject} has {len(dataset)} test rows, need {MMLU_PER_SUBJECT}")
        order = list(range(len(dataset)))
        random.Random(SEED).shuffle(order)
        for offset, index in enumerate(order[:MMLU_PER_SUBJECT]):
            row = dataset[int(index)]
            choices = [str(choice) for choice in row["choices"]]
            if len(choices) != 4:
                raise SystemExit(f"{subject} row {index} does not have 4 choices")
            question = str(row["question"]).strip()
            rows.append({
                "row_id": f"{subject}-{offset}",
                "subject": subject,
                "source_index": int(index),
                "question": question,
                "choices": choices,
                "answer_letter": letter_of(row["answer"]),
                "messages": mmlu_messages(question, choices),
            })
    return rows


def token_stats(tokenizer, rows: list[dict]) -> dict:
    lengths = []
    for index, row in enumerate(rows, start=1):
        lengths.append(n_tokens(tokenizer, row["messages"]))
        if index % 2000 == 0:
            print(f"tokenized {index}/{len(rows)}", flush=True)
    over = sum(length > MAX_LENGTH for length in lengths)
    return {
        "n": len(lengths),
        "p50": percentile(lengths, 0.50),
        "p95": percentile(lengths, 0.95),
        "max": max(lengths),
        "over_max_length": over,
        "fraction_over_max_length": over / len(lengths),
        "max_length": MAX_LENGTH,
    }


def fingerprint(rows: list[dict]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(row["question"].encode("utf-8"))
        digest.update(NL)
        digest.update(row["answer"].encode("utf-8"))
        digest.update(NL)
        digest.update(row["context"].encode("utf-8"))
        digest.update(NL)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and freeze the HomeWork4 splits")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if MANIFEST_PATH.exists() and not args.force:
        print(f"skip: {MANIFEST_PATH} exists. Pass --force to rebuild.", flush=True)
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"loading {DATASET_ID}", flush=True)
    sql_rows, n_raw = load_sql_rows()
    order = list(range(len(sql_rows)))
    random.Random(SEED).shuffle(order)
    cuts = {
        "train": order[:N_TRAIN],
        "validation": order[N_TRAIN:N_TRAIN + N_VALIDATION],
        "test": order[N_TRAIN + N_VALIDATION:N_TRAIN + N_VALIDATION + N_TEST],
    }
    splits = {
        name: [sql_record(row_id, name, sql_rows[index]) for row_id, index in enumerate(indices)]
        for name, indices in cuts.items()
    }
    print("loading MMLU subjects", flush=True)
    mmlu_rows = load_mmlu_rows()

    from transformers import AutoTokenizer

    print(f"loading tokenizer {MODEL_NAME}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    try:
        mask = assert_assistant_mask(
            tokenizer, splits["train"][0]["messages"], splits["train"][0]["answer"]
        )
        print(
            f"assistant mask {mask['assistant_tokens']}/{mask['sequence_tokens']}  {mask['note']}",
            flush=True,
        )
        print("counting train tokens", flush=True)
        tokens = token_stats(tokenizer, splits["train"])
    except Exception as exc:
        (DATA_DIR / "chat_template.jinja").write_text(tokenizer.chat_template or "", encoding="utf-8")
        raise SystemExit(f"chat template check failed: {exc}") from exc

    for name, rows in splits.items():
        write_jsonl(DATA_DIR / f"{name}.jsonl", rows)
    write_jsonl(DATA_DIR / "mmlu.jsonl", mmlu_rows)
    examples = [
        {"question": row["question"], "context": row["context"], "answer": row["answer"]}
        for row in splits["train"][:N_EXAMPLES]
    ]
    write_json(DATA_DIR / "examples.json", {"examples": examples})
    files = {}
    for name in ("train.jsonl", "validation.jsonl", "test.jsonl", "mmlu.jsonl"):
        path = DATA_DIR / name
        rows = sum(1 for line in path.open(encoding="utf-8") if line.strip())
        files[name] = {"sha256": sha256_file(path), "rows": rows}
    manifest = {
        "dataset_id": DATASET_ID,
        "dataset_revision": dataset_revision(DATASET_ID),
        "mmlu_dataset": MMLU_DATASET,
        "mmlu_revision": dataset_revision(MMLU_DATASET),
        "mmlu_subjects": list(MMLU_SUBJECTS),
        "mmlu_per_subject": MMLU_PER_SUBJECT,
        "model_name": MODEL_NAME,
        "seed": SEED,
        "n_raw": n_raw,
        "n_raw_nonempty": len(sql_rows),
        "n_train": N_TRAIN,
        "n_validation": N_VALIDATION,
        "n_test": N_TEST,
        "manual_test_indices": list(range(MANUAL_N)),
        "fingerprint_train": fingerprint(splits["train"]),
        "files": files,
        "tokens": tokens,
        "mask": {
            "note": mask["note"],
            "assistant_tokens": mask["assistant_tokens"],
            "sequence_tokens": mask["sequence_tokens"],
        },
    }
    write_json(MANIFEST_PATH, manifest)
    print(
        f"wrote {N_TRAIN} train, {N_VALIDATION} validation, {N_TEST} test. "
        f"p95={tokens['p95']} max={tokens['max']} truncated={tokens['fraction_over_max_length']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
