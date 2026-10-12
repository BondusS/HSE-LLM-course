"""Fill the results section of Readme.md from results/*/summary.json.

    python HomeWork2/make_report.py

Reads every successful and failed run, draws the dashboard figures, and
replaces the block between the RESULTS markers in Readme.md. The narrative
around that block is written by hand and is not touched.
"""

from __future__ import annotations

import json
from pathlib import Path

from experiments import EXPERIMENTS


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
README = ROOT / "Readme.md"
START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"

EXPERIMENT_BY_NAME = {item["name"]: item for item in EXPERIMENTS}


def load_runs() -> list[dict]:
    runs = []
    if not RESULTS.exists():
        return runs
    for path in sorted(RESULTS.glob("*/summary.json")):
        summary = json.loads(path.read_text())
        config_path = path.parent / "config.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        name = summary.get("name") or config.get("name") or path.parent.name
        base = EXPERIMENT_BY_NAME.get(name, {})
        runs.append({
            "dir": path.parent.name,
            "name": name,
            "phase": "confirm" if path.parent.name.endswith("_300s") else base.get("phase", ""),
            "mechanism": summary.get("mechanism") or config.get("mechanism") or base.get("mechanism", ""),
            "notes": config.get("notes") or base.get("notes", ""),
            "attention": summary.get("attention") or config.get("attention", ""),
            "requested_seconds": config.get("requested_seconds"),
            "training_config": config.get("training_config", {}),
            "summary": summary,
            "ok": isinstance(summary.get("tokens_per_second"), (int, float)),
        })
    return runs


def baseline_tps(runs: list[dict]) -> float | None:
    """Template batch 32x2 OOMs on this A100. The runnable denominator is 16x4."""
    by_dir = {run["dir"]: run for run in runs}
    for name in ("baseline", "baseline_16x4"):
        run = by_dir.get(name)
        if run and run["ok"]:
            return float(run["summary"]["tokens_per_second"])
    return None


def fmt(value, digits=0) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def config_cell(run: dict) -> str:
    cfg = run["training_config"]
    if not cfg:
        return run["mechanism"] or "—"
    parts = [
        f"bs={cfg.get('per_device_train_batch_size')}",
        f"accum={cfg.get('gradient_accumulation_steps')}",
        f"attn={run['attention']}",
    ]
    for key, label in (
        ("gradient_checkpointing", "ckpt"),
        ("packing", "pack"),
        ("padding_free", "padfree"),
        ("torch_compile", "compile"),
        ("use_liger_kernel", "liger"),
        ("activation_offloading", "offload"),
    ):
        if cfg.get(key):
            parts.append(label)
    return ", ".join(parts)


def table(runs: list[dict], base: float | None) -> str:
    header = (
        "| Запуск | Что менялось | Бюджет, с | tok/s | S | Пик, GiB | val loss | Шаги |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    order = {item["name"]: index for index, item in enumerate(EXPERIMENTS)}
    ranked = sorted(runs, key=lambda run: (order.get(run["name"], 99), run["dir"]))
    for run in ranked:
        summary = run["summary"]
        if run["ok"]:
            tps = float(summary["tokens_per_second"])
            speedup = tps / base if base else None
            lines.append(
                "| {dir} | {cfg} | {sec} | {tps} | {speed} | {mem} | {loss} | {steps} |".format(
                    dir=run["dir"],
                    cfg=config_cell(run),
                    sec=fmt(run["requested_seconds"]),
                    tps=fmt(tps, 0),
                    speed=fmt(speedup, 2) if speedup is not None else "—",
                    mem=fmt(summary.get("peak_allocated_gib"), 2),
                    loss=fmt(summary.get("validation_loss"), 3),
                    steps=fmt(summary.get("optimizer_steps")),
                )
            )
        else:
            lines.append(
                "| {dir} | {cfg} | {sec} | FAIL | — | — | — | {err} |".format(
                    dir=run["dir"],
                    cfg=config_cell(run),
                    sec=fmt(run["requested_seconds"]),
                    err=summary.get("error_type") or "failed",
                )
            )
    return "\n".join(lines)


def effects(runs: list[dict], base: float | None) -> str:
    """Three factual comparisons. No claim is emitted unless both sides ran."""
    by_dir = {run["dir"]: run for run in runs if run["ok"]}
    paragraphs: list[str] = []

    def tps(name: str) -> float | None:
        run = by_dir.get(name)
        return float(run["summary"]["tokens_per_second"]) if run else None

    def mem(name: str) -> float | None:
        run = by_dir.get(name)
        return float(run["summary"]["peak_allocated_gib"]) if run else None

    def loss(name: str) -> float | None:
        run = by_dir.get(name)
        value = run["summary"].get("validation_loss") if run else None
        return float(value) if isinstance(value, (int, float)) else None

    def ratio(name: str) -> str | None:
        value = tps(name)
        if value is None or not base:
            return None
        return f"{value / base:.2f}× ({value:.0f} tok/s против {base:.0f})"

    # 1. Attention / kernel swap at the same batch.
    if ratio("flash_attn2") and ratio("liger") and mem("liger") is not None and mem("baseline") is not None:
        faster = "FlashAttention-2" if (tps("flash_attn2") or 0) >= (tps("liger") or 0) else "Liger"
        paragraphs.append(
            "1. Смена ядра при том же батче 32×2 не одинаково полезна. "
            f"FlashAttention-2 дал {ratio('flash_attn2')}, Liger — {ratio('liger')}. "
            f"Быстрее из двух — {faster}. "
            "FlashAttention не пишет матрицу внимания в HBM. Liger сплавляет RMSNorm, "
            "SwiGLU и linear-cross-entropy и не материализует логиты размера vocab 50257: "
            f"пик {mem('liger'):.2f} GiB против {mem('baseline'):.2f} GiB у бейзлайна. "
            "На контексте 512 внимание — не единственный потребитель времени, поэтому "
            "выигрыш ядра и выигрыш fused-loss не обязаны совпасть."
        )
    elif ratio("flash_attn2"):
        paragraphs.append(
            f"1. FlashAttention-2 при том же батче, что у бейзлайна, дал {ratio('flash_attn2')}. "
            "Меняется только реализация внимания: SDPA на A100 считает то же самое, "
            "но FlashAttention-2 не пишет матрицу внимания в HBM."
        )

    # 2. Memory techniques cost speed.
    if tps("grad_ckpt") is not None and mem("grad_ckpt") is not None and mem("baseline") is not None:
        paragraphs.append(
            "2. Activation checkpointing меняет память на скорость, а не ускоряет. "
            f"Пик упал с {mem('baseline'):.2f} до {mem('grad_ckpt'):.2f} GiB, "
            f"скорость стала {ratio('grad_ckpt')}. "
            "Backward заново считает активации 12 слоёв, поэтому каждый шаг оптимизатора "
            "дороже, а полезных токенов за секунду меньше. Activation offloading, если он "
            "дошёл до summary, делает то же самое через PCIe: активации уезжают в CPU и "
            "возвращаются на backward. Для метрики tokens_per_second это проигрыш, "
            "пока батч и так помещается."
        )

    # 3. Combination is not the sum of the parts.
    combo_names = [run["dir"] for run in runs if run["ok"] and "+" in run["mechanism"] and not run["dir"].endswith("_300s")]
    if combo_names and base:
        best_combo = max(combo_names, key=lambda name: tps(name) or 0)
        components = {
            "fa2_liger": ["flash_attn2", "liger"],
            "fa2_compile": ["flash_attn2", "torch_compile"],
            "pack_fa2_liger": ["packing", "flash_attn2", "liger"],
            "pack_fa2_liger_bs32": ["packing", "flash_attn2", "liger"],
            "ckpt_offload": ["grad_ckpt", "activation_offload"],
        }
        labels = {
            "flash_attn2": "FlashAttention-2",
            "liger": "Liger",
            "packing": "packing",
            "torch_compile": "torch.compile",
            "grad_ckpt": "checkpointing",
            "activation_offload": "offloading",
        }
        graded = best_combo + "_300s" if (best_combo + "_300s") in by_dir else best_combo
        text = (
            f"3. Сочетание не равно сумме. Лучшая связка на скрине — `{best_combo}` "
            f"({ratio(best_combo)}). "
        )
        individuals = []
        for piece in components.get(best_combo, []):
            if tps(piece) is not None:
                individuals.append(f"{labels[piece]} по отдельности {tps(piece) / base:.2f}×")
        if individuals:
            text += "По отдельности: " + "; ".join(individuals) + ". "
        text += (
            "Ядра делят один и тот же forward, поэтому второе ускорение применяется "
            "к уже ужатому шагу и даёт меньше, чем в изоляции. Packing меняет ещё и "
            "знаменатель метрики: в батч попадает больше целевых токенов и меньше pad, "
            "поэтому tokens_per_second растёт даже если шаг в миллисекундах не стал короче. "
            f"Подтверждающий прогон `{graded}` — {ratio(graded) or 'не снят'}."
        )
        paragraphs.append(text)

    if len(paragraphs) < 3 and tps("batch_8x8") and tps("batch_64x1"):
        paragraphs.append(
            "Форма батча при фиксированных 64 последовательностях на шаг оптимизатора "
            f"тоже видна: micro-batch 8×8 дал {ratio('batch_8x8')}, micro-batch 64×1 — "
            f"{ratio('batch_64x1')}. Крупный micro-batch лучше насыщает GPU, мелкий "
            "режет пик памяти ценой лишних запусков ядра. Это не меняет число целевых "
            "токенов на шаг, только то, сколько таких шагов умещается в секунду."
        )
    if not paragraphs:
        return (
            "Сравнивать пока нечего: в `results/` нет успешного `summary.json`. "
            "После очереди на A100 этот блок перезапишется."
        )
    return "\n\n".join(paragraphs)


def length_paragraph() -> str:
    dataset = ROOT / "data" / "dataset"
    if not dataset.exists():
        return ""
    try:
        from datasets import load_from_disk
    except ImportError:
        return ""
    train = load_from_disk(str(dataset))["train"]
    lengths = [len(row["input_ids"]) for row in train]
    if not lengths:
        return ""
    lengths.sort()
    n = len(lengths)
    mean = sum(lengths) / n
    p50 = lengths[n // 2]
    padded = sum(512 - length for length in lengths) / sum(lengths)
    return (
        f"В обучающей выборке {n} абзацев, медиана длины {p50}, средняя {mean:.0f}. "
        f"Если паддить каждый пример до 512, доля pad от всех токенов была бы {padded:.0%}. "
        "Именно эту долю packing и padding-free перестают гонять через GPU.\n\n"
    )


def draw(runs: list[dict], base: float | None) -> list[str]:
    ok = [run for run in runs if run["ok"] and not run["dir"].endswith("_300s")]
    if not ok:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    names = [run["dir"] for run in ok]
    tps = [float(run["summary"]["tokens_per_second"]) for run in ok]
    mem = [float(run["summary"]["peak_allocated_gib"]) for run in ok]
    loss = [run["summary"].get("validation_loss") for run in ok]
    colors = []
    for run in ok:
        if run["name"] == "baseline":
            colors.append("#4C566A")
        elif "+" in run["mechanism"]:
            colors.append("#C47B2B")
        else:
            colors.append("#3B6EA5")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    fig.suptitle("Одна GPU, полезные токены. Серый — бейзлайн, синий — один механизм, рыжий — связка",
                 fontsize=12)

    order = sorted(range(len(ok)), key=lambda i: tps[i])
    axes[0, 0].barh([names[i] for i in order], [tps[i] for i in order], color=[colors[i] for i in order])
    if base:
        axes[0, 0].axvline(base, color="#4C566A", ls="--", lw=1)
    axes[0, 0].set_xlabel("tokens_per_second")
    axes[0, 0].set_title("Скорость, без первых 10 шагов")

    axes[0, 1].barh(names, mem, color=colors)
    axes[0, 1].set_xlabel("peak allocated, GiB")
    axes[0, 1].set_title("Пик GPU-памяти")

    axes[1, 0].scatter(mem, tps, c=colors, s=60, zorder=3)
    # Offset by rank so the cluster around 7-8k tok/s does not pile up.
    labelled = sorted(zip(ok, mem, tps), key=lambda item: item[2])
    for index, (run, x, y) in enumerate(labelled):
        axes[1, 0].annotate(
            run["dir"],
            (x, y),
            textcoords="offset points",
            xytext=(6, -8 + (index % 5) * 7),
            fontsize=7,
        )
    axes[1, 0].set_xlabel("peak allocated, GiB")
    axes[1, 0].set_ylabel("tokens_per_second")
    axes[1, 0].set_title("Память против скорости")

    loss_names = [name for name, value in zip(names, loss) if isinstance(value, (int, float))]
    loss_values = [value for value in loss if isinstance(value, (int, float))]
    loss_colors = [color for color, value in zip(colors, loss) if isinstance(value, (int, float))]
    axes[1, 1].barh(loss_names, loss_values, color=loss_colors)
    axes[1, 1].set_xlabel("validation_loss")
    axes[1, 1].set_title("Валидация, 512 примеров, с нуля")

    dashboard = FIGURES / "dashboard.png"
    fig.savefig(dashboard, dpi=160)
    plt.close(fig)

    # Step-time traces for the 300 s runs, so a short screen cannot hide a stall.
    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    drawn = 0
    for run in runs:
        if not run["ok"]:
            continue
        if run["dir"] not in {"baseline_16x4", "pack_fa2_liger_300s", "pack_fa2_liger_bs32_300s"}:
            continue
        steps_path = RESULTS / run["dir"] / "steps.json"
        if not steps_path.exists():
            continue
        steps = json.loads(steps_path.read_text())
        measured = [step for step in steps if not step.get("warmup")]
        if not measured:
            continue
        ax.plot(
            [step["elapsed_seconds"] for step in measured],
            [step["target_tokens"] / step["step_seconds"] for step in measured],
            label=run["dir"],
            lw=1.4,
        )
        drawn += 1
    ax.set_xlabel("секунды от старта обучения")
    ax.set_ylabel("tok/s на шаге")
    ax.set_title("Устойчивость 300-секундных прогонов, без 10 шагов прогрева")
    if drawn:
        ax.legend(fontsize=8)
        trace = FIGURES / "step_throughput.png"
        fig.savefig(trace, dpi=160)
        plt.close(fig)
        return [dashboard.name, trace.name]
    plt.close(fig)
    return [dashboard.name]


def render(runs: list[dict]) -> str:
    base = baseline_tps(runs)
    gpu = next((run["summary"].get("gpu_name") for run in runs if run["summary"].get("gpu_name")), None)
    confirms = [run for run in runs if run["ok"] and run["dir"].endswith("_300s")]
    if base and confirms:
        best = max(confirms, key=lambda run: run["summary"]["tokens_per_second"])
        speedup = best["summary"]["tokens_per_second"] / base
        headline = (
            f"Бейзлайн на 300 с: **{base:.0f} tok/s**. "
            f"Лучший подтверждающий прогон — `{best['dir']}`, "
            f"**{best['summary']['tokens_per_second']:.0f} tok/s**, "
            f"**S = {speedup:.2f}**."
        )
    elif base:
        headline = (
            f"Бейзлайн на 300 с: **{base:.0f} tok/s**. "
            "Подтверждающих 300-секундных прогонов оптимизаций ещё нет: "
            "S ниже посчитан по скринам и будет заменён после `--confirm-only`."
        )
    else:
        headline = "Бейзлайн ещё не снят. Таблица появится после `run_experiments.py`."
    if gpu:
        headline += f" GPU: {gpu}."

    figures = draw(runs, base)
    figure_md = "\n\n".join(f"![dashboard](figures/{name})" for name in figures)
    body = "\n\n".join(part for part in (
        headline,
        length_paragraph().rstrip(),
        table(runs, base),
        figure_md,
        effects(runs, base),
    ) if part)
    return body + "\n"


def main() -> None:
    runs = load_runs()
    block = render(runs)
    text = README.read_text()
    if START not in text or END not in text:
        raise SystemExit(f"{README} has no {START} / {END} markers")
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    README.write_text(f"{before}{START}\n{block}{END}{after}")
    print(f"updated {README} from {len(runs)} runs")


if __name__ == "__main__":
    main()
