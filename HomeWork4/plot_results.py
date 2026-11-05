"""Figures for the report. Missing runs are skipped."""

from __future__ import annotations

import json
from pathlib import Path

from experiments import BY_NAME, EVAL_DIR, FIGURES_DIR, RUNS_DIR

PANELS = [
    ("r", ["lora_r_4", "lora_r_8", "lora_baseline", "lora_r_32", "lora_r_64"]),
    ("alpha", ["lora_alpha_8", "lora_alpha_16", "lora_baseline", "lora_alpha_64", "lora_alpha_128"]),
    ("dropout", ["lora_dropout_0", "lora_baseline", "lora_dropout_0_1", "lora_dropout_0_2"]),
    ("target_modules", ["lora_targets_qv", "lora_baseline", "lora_targets_attn_mlp"]),
]
MAIN_NAMES = ["base", "full_ft", "lora_baseline"]
MAIN_LABELS = ["base", "full FT", "LoRA"]


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def metrics_of(name: str) -> dict | None:
    return read_json(EVAL_DIR / name / "metrics.json")


def summary_of(name: str) -> dict | None:
    summary = read_json(RUNS_DIR / name / "summary.json")
    if not summary or summary.get("status") != "ok" or summary.get("smoke"):
        return None
    return summary


def exact_of(name: str) -> float | None:
    metrics = metrics_of(name)
    if not metrics:
        return None
    value = (metrics.get("sql") or {}).get("exact_match")
    return value if isinstance(value, (int, float)) else None


def mmlu_of(name: str) -> float | None:
    metrics = metrics_of(name)
    if not metrics:
        return None
    value = (metrics.get("mmlu") or {}).get("mmlu_accuracy")
    return value if isinstance(value, (int, float)) else None


def minutes_of(summary: dict) -> float | None:
    runtime = (summary.get("train_metrics") or {}).get("train_runtime")
    if isinstance(runtime, (int, float)):
        return runtime / 60.0
    seconds = summary.get("train_seconds")
    if isinstance(seconds, (int, float)):
        return seconds / 60.0
    return None


def tick(name: str, panel: str) -> str:
    experiment = BY_NAME[name]
    if panel == "r":
        return str(experiment["r"])
    if panel == "alpha":
        return str(experiment["alpha"])
    if panel == "dropout":
        return str(experiment["dropout"])
    if name == "lora_targets_qv":
        return "q,v"
    if name == "lora_baseline":
        return "attn"
    return "attn+mlp"


def save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=140, bbox_inches="tight")


def plot_main(plt) -> bool:
    exact = [exact_of(name) for name in MAIN_NAMES]
    mmlu = [mmlu_of(name) for name in MAIN_NAMES]
    if not any(value is not None for value in exact + mmlu):
        return False
    import numpy as np

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    positions = np.arange(len(MAIN_NAMES))
    width = 0.36
    exact_x = [position for position, value in zip(positions, exact) if value is not None]
    exact_y = [value for value in exact if value is not None]
    mmlu_x = [position for position, value in zip(positions, mmlu) if value is not None]
    mmlu_y = [value for value in mmlu if value is not None]
    if exact_y:
        ax.bar(np.asarray(exact_x) - width / 2, exact_y, width, label="exact match", color="#4C72B0")
    if mmlu_y:
        ax.bar(np.asarray(mmlu_x) + width / 2, mmlu_y, width, label="MMLU", color="#55A868")
    ax.set_xticks(positions, MAIN_LABELS)
    ax.set_ylim(0, 1)
    ax.set_ylabel("доля")
    ax.set_title("Base, full FT и baseline LoRA")
    ax.legend()
    fig.tight_layout()
    save(fig, "exact_match.png")
    plt.close(fig)
    return True


def plot_sweeps(plt) -> bool:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    drawn = False
    for ax, (panel, names) in zip(axes.ravel(), PANELS):
        xs = list(range(len(names)))
        exact = [exact_of(name) for name in names]
        mmlu = [mmlu_of(name) for name in names]
        if any(value is not None for value in exact):
            ax.plot(
                [x for x, value in zip(xs, exact) if value is not None],
                [value for value in exact if value is not None],
                marker="o",
                color="#4C72B0",
                label="exact match",
            )
            drawn = True
        if any(value is not None for value in mmlu):
            ax.plot(
                [x for x, value in zip(xs, mmlu) if value is not None],
                [value for value in mmlu if value is not None],
                marker="s",
                color="#55A868",
                label="MMLU",
            )
            drawn = True
        ax.set_xticks(xs, [tick(name, panel) for name in names])
        ax.set_ylim(0, 1)
        ax.set_title(panel)
        ax.set_ylabel("доля")
        ax.legend(fontsize=8)
    if not drawn:
        plt.close(fig)
        return False
    fig.suptitle("Один фактор LoRA за раз")
    fig.tight_layout()
    save(fig, "lora_sweeps.png")
    plt.close(fig)
    return True


def plot_cost(plt) -> bool:
    rows = []
    for name, label in (("full_ft", "full FT"), ("lora_baseline", "LoRA")):
        summary = summary_of(name)
        if not summary:
            continue
        rows.append((label, minutes_of(summary), summary.get("peak_allocated_gib")))
    if not rows:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8))
    labels = [row[0] for row in rows]
    minutes = [0 if row[1] is None else row[1] for row in rows]
    memory = [0 if row[2] is None else row[2] for row in rows]
    axes[0].bar(labels, minutes, color="#4C72B0")
    axes[0].set_ylabel("минуты")
    axes[0].set_title("Время обучения")
    axes[1].bar(labels, memory, color="#C44E52")
    axes[1].set_ylabel("ГиБ")
    axes[1].set_title("Пик torch allocated")
    fig.tight_layout()
    save(fig, "cost.png")
    plt.close(fig)
    return True


def main() -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is not installed") from exc
    wrote = [plot_main(plt), plot_sweeps(plt), plot_cost(plt)]
    if not any(wrote):
        print("no metrics yet; figures were not written", flush=True)
        return
    print(f"wrote figures in {FIGURES_DIR}", flush=True)


if __name__ == "__main__":
    main()
