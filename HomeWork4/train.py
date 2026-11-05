"""One HomeWork4 training run.

Writes summary.json even when training fails, so the queue can continue.
LoRA is attached with get_peft_model once. SFTTrainer does not get peft_config:
a second wrap would train an adapter of an adapter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_DISABLE_TELEMETRY", "1")

from experiments import (
    BY_NAME,
    DATA_DIR,
    EFFECTIVE_BATCH,
    EPOCHS,
    MANIFEST_PATH,
    MAX_LENGTH,
    MODEL_NAME,
    SEED,
    SMOKE_ROWS,
    SMOKE_STEPS,
    WARMUP_RATIO,
)
from formatting import TemplateError, assert_assistant_mask


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_files(manifest: dict) -> None:
    recorded = manifest.get("files") or {}
    for name in ("train.jsonl", "validation.jsonl", "test.jsonl", "mmlu.jsonl"):
        path = DATA_DIR / name
        info = recorded.get(name)
        if not path.exists() or not info:
            raise SystemExit(f"missing {path}. Run prepare_data.py first.")
        digest = sha256_file(path)
        if digest != info["sha256"]:
            raise SystemExit(f"{name} hash changed. Run prepare_data.py --force.")
        count = sum(1 for line in path.open(encoding="utf-8") if line.strip())
        if count != info["rows"]:
            raise SystemExit(f"{name} row count changed. Run prepare_data.py --force.")


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        try:
            return jsonable(value.item())
        except Exception:
            return str(value)
    return str(value)


def parameter_counts(model) -> dict:
    seen = set()
    total = 0
    trainable = 0
    for param in model.parameters():
        identity = id(param)
        if identity in seen:
            continue
        seen.add(identity)
        count = param.numel()
        total += count
        if param.requires_grad:
            trainable += count
    return {
        "total": total,
        "trainable": trainable,
        "trainable_pct": (100.0 * trainable / total) if total else 0.0,
    }


def library_versions() -> dict:
    import accelerate
    import datasets
    import peft
    import torch
    import transformers
    import trl

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "trl": trl.__version__,
        "peft": peft.__version__,
        "datasets": datasets.__version__,
        "accelerate": accelerate.__version__,
        "cuda": torch.version.cuda,
    }


def gpu_info() -> dict:
    import torch

    props = torch.cuda.get_device_properties(0)
    return {
        "name": torch.cuda.get_device_name(0),
        "total_gib": props.total_memory / (1024 ** 3),
    }


def gpu_index() -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    return visible if visible.isdigit() else "0"


class MemoryPoller:
    def __init__(self) -> None:
        self.peak_mib = None
        self.error = None
        self._stop = None
        self._thread = None

    def start(self) -> None:
        import subprocess
        import threading

        self._stop = threading.Event()
        index = gpu_index()

        def run() -> None:
            while not self._stop.is_set():
                try:
                    completed = subprocess.run(
                        [
                            "nvidia-smi",
                            "-i",
                            index,
                            "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits",
                        ],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    digits = "".join(ch for ch in completed.stdout.splitlines()[:1][0] if ch.isdigit()) if completed.stdout.strip() else ""
                    if digits:
                        value = int(digits)
                        self.peak_mib = value if self.peak_mib is None else max(self.peak_mib, value)
                except Exception as exc:
                    self.error = str(exc)
                self._stop.wait(2.0)

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


def slim_log(log_history) -> list[dict]:
    keys = (
        "epoch",
        "step",
        "loss",
        "eval_loss",
        "mean_token_accuracy",
        "eval_mean_token_accuracy",
        "learning_rate",
    )
    rows = []
    for event in log_history:
        row = {key: event[key] for key in keys if key in event}
        if row:
            rows.append(jsonable(row))
    return rows


def write_summary(path: Path, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one HomeWork4 configuration")
    parser.add_argument("--name", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.name not in BY_NAME:
        raise SystemExit(f"unknown experiment {args.name}")
    experiment = BY_NAME[args.name]
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"{output_dir} is not empty. The runner should retire it first.")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available.")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("This protocol needs bf16.")

    set_seed(SEED)
    summary = {
        "name": args.name,
        "status": "error",
        "smoke": bool(args.smoke),
        "experiment": experiment,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
    }
    poller = MemoryPoller()
    tokenizer = None
    failed: BaseException | None = None
    try:
        effective = experiment["per_device_train_batch_size"] * experiment["gradient_accumulation_steps"]
        if effective != EFFECTIVE_BATCH:
            raise SystemExit(f"effective batch is {effective}, expected {EFFECTIVE_BATCH}")
        if not MANIFEST_PATH.exists():
            raise SystemExit(f"missing {MANIFEST_PATH}. Run prepare_data.py first.")
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        verify_files(manifest)
        summary["data"] = {
            "dataset_revision": manifest.get("dataset_revision"),
            "train_sha256": manifest["files"]["train.jsonl"]["sha256"],
            "test_sha256": manifest["files"]["test.jsonl"]["sha256"],
            "n_train": manifest.get("n_train"),
            "n_validation": manifest.get("n_validation"),
            "n_test": manifest.get("n_test"),
            "fraction_over_max_length": (manifest.get("tokens") or {}).get("fraction_over_max_length"),
        }

        train_rows = read_jsonl(DATA_DIR / "train.jsonl")
        eval_rows = None if args.smoke else read_jsonl(DATA_DIR / "validation.jsonl")
        if args.smoke:
            train_rows = train_rows[:SMOKE_ROWS]
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"run {args.name} smoke={args.smoke} rows={len(train_rows)}", flush=True)

        load_started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda")
        summary["load_seconds"] = time.perf_counter() - load_started
        summary["model_revision"] = getattr(model.config, "_commit_hash", None)
        summary["versions"] = library_versions()
        summary["gpu"] = gpu_info()

        checks = [
            assert_assistant_mask(tokenizer, row["messages"], row["answer"])
            for row in train_rows[:3]
        ]
        summary["mask"] = checks[0]
        print(
            f"assistant mask {checks[0]['assistant_tokens']}/{checks[0]['sequence_tokens']}",
            flush=True,
        )

        model.config.use_cache = False
        if experiment["method"] == "lora":
            missing = [
                name
                for name in experiment["target_modules"]
                if not any(name in module_name for module_name, _module in model.named_modules())
            ]
            if missing:
                raise SystemExit("target modules not found: " + ", ".join(missing))
            model = get_peft_model(
                model,
                LoraConfig(
                    r=experiment["r"],
                    lora_alpha=experiment["alpha"],
                    lora_dropout=experiment["dropout"],
                    target_modules=list(experiment["target_modules"]),
                    bias="none",
                    task_type=TaskType.CAUSAL_LM,
                ),
            )
            model.config.use_cache = False
            if hasattr(model, "print_trainable_parameters"):
                model.print_trainable_parameters()
        summary["parameters"] = parameter_counts(model)

        train_dataset = Dataset.from_list([{"messages": row["messages"]} for row in train_rows])
        eval_dataset = None
        if eval_rows is not None:
            eval_dataset = Dataset.from_list([{"messages": row["messages"]} for row in eval_rows])
        config = SFTConfig(
            output_dir=str(output_dir),
            num_train_epochs=EPOCHS,
            max_steps=SMOKE_STEPS if args.smoke else -1,
            per_device_train_batch_size=experiment["per_device_train_batch_size"],
            per_device_eval_batch_size=experiment["per_device_eval_batch_size"],
            gradient_accumulation_steps=experiment["gradient_accumulation_steps"],
            learning_rate=experiment["learning_rate"],
            lr_scheduler_type="cosine",
            warmup_ratio=WARMUP_RATIO,
            weight_decay=0.0,
            max_length=MAX_LENGTH,
            assistant_only_loss=True,
            packing=False,
            bf16=True,
            fp16=False,
            tf32=True,
            gradient_checkpointing=experiment["gradient_checkpointing"],
            gradient_checkpointing_kwargs=(
                {"use_reentrant": False} if experiment["gradient_checkpointing"] else None
            ),
            logging_steps=1 if args.smoke else 20,
            logging_first_step=True,
            eval_strategy="no" if args.smoke else "epoch",
            do_eval=not args.smoke,
            save_strategy="no",
            report_to="none",
            seed=SEED,
            data_seed=SEED,
            eos_token="<|im_end|>",
            optim="adamw_torch_fused",
            dataset_num_proc=1,
            dataloader_num_workers=0,
        )
        trainer = SFTTrainer(
            model=model,
            args=config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
        )
        poller.start()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = trainer.train()
        summary["train_seconds"] = time.perf_counter() - started
        summary["train_metrics"] = jsonable(dict(result.metrics))
        summary["global_step"] = int(trainer.state.global_step)
        summary["log"] = slim_log(trainer.state.log_history)
        model.config.use_cache = True
        if args.smoke:
            summary["saved"] = False
        else:
            trainer.save_model(str(output_dir))
            tokenizer.save_pretrained(output_dir)
            summary["saved"] = True
        summary["status"] = "ok"
    except BaseException as exc:
        failed = exc
        summary["error_type"] = type(exc).__name__
        summary["error"] = str(exc)[:2000]
        summary["traceback"] = traceback.format_exc()[-4000:]
        summary["oom"] = "out of memory" in str(exc).lower()
        if isinstance(exc, KeyboardInterrupt):
            summary["status"] = "interrupted"
        if isinstance(exc, TemplateError) and tokenizer is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "chat_template.jinja").write_text(
                tokenizer.chat_template or "", encoding="utf-8"
            )
        print(f"FAILED {args.name}: {type(exc).__name__}: {exc}", flush=True)
    finally:
        poller.stop()
        summary["peak_nvidia_smi_mib"] = poller.peak_mib
        summary["nvidia_smi_error"] = poller.error
        try:
            import torch

            if torch.cuda.is_available():
                summary["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / (1024 ** 3)
                summary["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / (1024 ** 3)
        except Exception:
            pass
        summary["completed_at"] = datetime.now(timezone.utc).isoformat()
        write_summary(output_dir / "summary.json", summary)
    if isinstance(failed, KeyboardInterrupt):
        raise failed
    if failed is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
