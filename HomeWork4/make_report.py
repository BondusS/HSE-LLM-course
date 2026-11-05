"""Fill the RESULTS block in README.md from run artifacts.

Numbers come from summary.json and metrics.json. This script does not write
the conclusion: that section stays outside the markers.
"""

from __future__ import annotations

import json
from pathlib import Path

from experiments import DATA_DIR, EVAL_DIR, EXPERIMENTS, FIGURES_DIR, MANUAL_PATH, MANIFEST_PATH, ROOT, RUNS_DIR

README = ROOT / "README.md"
START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"
MAIN = ("base", "full_ft", "lora_baseline")


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def summary_of(name: str) -> dict | None:
    return read_json(RUNS_DIR / name / "summary.json")


def metrics_of(name: str) -> dict | None:
    return read_json(EVAL_DIR / name / "metrics.json")


def cell(value, digits: int = 3) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "—"
    return f"{value:.{digits}f}"


def rate(block: dict | None, key: str, count_key: str | None = None) -> str:
    if not block or not isinstance(block.get(key), (int, float)):
        return "—"
    text = f"{block[key]:.3f}"
    if count_key and isinstance(block.get(count_key), int) and isinstance(block.get("n"), int):
        text += f" ({block[count_key]}/{block['n']})"
    return text


def minutes_of(summary: dict | None) -> str:
    if not summary or summary.get("status") != "ok":
        return "—"
    runtime = (summary.get("train_metrics") or {}).get("train_runtime")
    if isinstance(runtime, (int, float)):
        return f"{runtime / 60.0:.1f}"
    if isinstance(summary.get("train_seconds"), (int, float)):
        return f"{summary['train_seconds'] / 60.0:.1f}"
    return "—"


def params_of(summary: dict | None) -> str:
    if not summary or summary.get("status") != "ok":
        return "—"
    info = summary.get("parameters") or {}
    trainable = info.get("trainable")
    if not isinstance(trainable, int):
        return "—"
    text = f"{trainable:,}".replace(",", " ")
    pct = info.get("trainable_pct")
    if isinstance(pct, (int, float)):
        text += f" ({pct:.4f}%)"
    return text


def gib(value) -> str:
    return cell(value, 2) if isinstance(value, (int, float)) and not isinstance(value, bool) else "—"


def smi_gib(summary: dict | None) -> str:
    if not summary or not isinstance(summary.get("peak_nvidia_smi_mib"), (int, float)):
        return "—"
    return f"{summary['peak_nvidia_smi_mib'] / 1024:.2f}"


def status_of(summary: dict | None) -> str:
    if not summary:
        return "нет"
    if summary.get("status") == "ok":
        return "ok"
    return str(summary.get("error_type") or summary.get("status") or "error")


def hardware(summary: dict | None) -> str:
    if not summary:
        return "Прогона ещё нет: GPU и версии появятся из summary.json."
    gpu = summary.get("gpu") or {}
    versions = summary.get("versions") or {}
    name = gpu.get("name") or "—"
    total = gpu.get("total_gib")
    total_text = f"{total:.1f} ГиБ" if isinstance(total, (int, float)) else "—"
    parts = [
        f"GPU: {name}, {total_text}.",
        "Версии из summary.json: "
        + ", ".join(
            f"{key} {versions.get(key)}"
            for key in ("torch", "transformers", "trl", "peft", "datasets", "cuda")
            if versions.get(key)
        )
        + ".",
    ]
    return " ".join(parts)


def first_hardware() -> dict | None:
    order = ["full_ft", "lora_baseline"] + [experiment["name"] for experiment in EXPERIMENTS]
    seen = []
    for name in order:
        if name in seen:
            continue
        seen.append(name)
        summary = summary_of(name)
        if summary and summary.get("status") == "ok" and summary.get("gpu"):
            return summary
    return None


def dataset_section() -> list[str]:
    manifest = read_json(MANIFEST_PATH)
    examples = read_json(DATA_DIR / "examples.json")
    lines = ["## Данные прогона", ""]
    if not manifest:
        lines.append("Сплит ещё не заморожен: на машине с GPU нужен `python prepare_data.py`.")
        lines.append("")
        return lines
    tokens = manifest.get("tokens") or {}
    lines.append(
        f"Revision датасета: `{manifest.get('dataset_revision')}`. "
        f"Непустых строк: {manifest.get('n_raw_nonempty')} из {manifest.get('n_raw')}. "
        f"Взяты {manifest.get('n_train')} train / {manifest.get('n_validation')} validation / "
        f"{manifest.get('n_test')} test, seed {manifest.get('seed')}."
    )
    lines.append("")
    if tokens:
        fraction = tokens.get("fraction_over_max_length")
        fraction_text = f"{fraction:.3f}" if isinstance(fraction, (int, float)) else "—"
        lines.append(
            f"Длины train после шаблона: p50={tokens.get('p50')}, p95={tokens.get('p95')}, "
            f"max={tokens.get('max')}. Доля длиннее {tokens.get('max_length')}: {fraction_text}. "
            "Обрезка общая для всех прогонов, `max_length` не менялся."
        )
        lines.append("")
    mask = manifest.get("mask") or {}
    if mask:
        lines.append(
            f"Маска на первом train-примере: {mask.get('assistant_tokens')} токенов assistant "
            f"из {mask.get('sequence_tokens')}. {mask.get('note')}."
        )
        lines.append("")
    rows = (examples or {}).get("examples") or []
    if rows:
        lines.append("Три примера замороженного train:")
        lines.append("")
        for index, row in enumerate(rows, start=1):
            context = row.get("context") or ""
            if len(context) > 700:
                context = context[:700] + "\n..."
            lines.append(f"### Пример {index}")
            lines.append("")
            lines.append("Вопрос: " + (row.get("question") or ""))
            lines.append("")
            lines.append("```")
            lines.append(context.replace("```", "'''"))
            lines.append("```")
            lines.append("")
            lines.append("Ответ: `" + (row.get("answer") or "").replace("`", "'") + "`")
            lines.append("")
    return lines


def comparison_table() -> list[str]:
    lines = [
        "## Сравнение base, full FT и baseline LoRA",
        "",
        "| Модель | exact match | token F1 | один SQL | MMLU | обучаемые | минуты | torch ГиБ | nvidia-smi ГиБ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in MAIN:
        summary = None if name == "base" else summary_of(name)
        metrics = metrics_of(name)
        sql = (metrics or {}).get("sql")
        mmlu = (metrics or {}).get("mmlu")
        lines.append(
            "| "
            + " | ".join([
                name,
                rate(sql, "exact_match", "n_exact"),
                rate(sql, "token_f1"),
                rate(sql, "single_sql_rate"),
                rate(mmlu, "mmlu_accuracy", "n_correct"),
                "—" if name == "base" else params_of(summary),
                "—" if name == "base" else minutes_of(summary),
                "—" if name == "base" else gib((summary or {}).get("peak_allocated_gib")),
                "—" if name == "base" else smi_gib(summary),
            ])
            + " |"
        )
    lines.append("")
    return lines


def grid_table() -> list[str]:
    lines = [
        "## Сетка LoRA и full FT",
        "",
        "| Прогон | фактор | exact | token F1 | один SQL | MMLU | обучаемые | минуты | torch ГиБ | статус |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for experiment in EXPERIMENTS:
        name = experiment["name"]
        summary = summary_of(name)
        metrics = metrics_of(name)
        sql = (metrics or {}).get("sql")
        mmlu = (metrics or {}).get("mmlu")
        lines.append(
            "| "
            + " | ".join([
                name,
                str(experiment["factor"]),
                rate(sql, "exact_match", "n_exact"),
                rate(sql, "token_f1"),
                rate(sql, "single_sql_rate"),
                rate(mmlu, "mmlu_accuracy", "n_correct"),
                params_of(summary),
                minutes_of(summary),
                gib((summary or {}).get("peak_allocated_gib")),
                status_of(summary),
            ])
            + " |"
        )
    lines.append("")
    return lines


def epoch_table(name: str) -> list[str]:
    summary = summary_of(name)
    events = (summary or {}).get("log") or []
    rows = []
    last_train = None
    for event in events:
        if "loss" in event and "eval_loss" not in event:
            last_train = event.get("loss")
        if "eval_loss" in event:
            rows.append((event.get("epoch"), last_train, event.get("eval_loss")))
    if not rows:
        return []
    lines = [f"### Loss по эпохам: {name}", "", "| Эпоха | train loss | eval loss |", "|---:|---:|---:|"]
    for epoch, train_loss, eval_loss in rows:
        lines.append(f"| {cell(epoch, 0)} | {cell(train_loss)} | {cell(eval_loss)} |")
    lines.append("")
    lines.append(
        "Train loss в этой таблице — последняя точка лога на эпохе, не среднее по эпохе. "
        "Среднее за весь прогон лежит в `train_metrics.train_loss`."
    )
    lines.append("")
    return lines


def figures() -> list[str]:
    lines = []
    for name, caption in (
        ("exact_match.png", "Base, full FT и baseline LoRA"),
        ("lora_sweeps.png", "Сетка LoRA"),
        ("cost.png", "Время и пик памяти"),
    ):
        if (FIGURES_DIR / name).exists():
            lines.append(f"![{caption}](figures/{name})")
            lines.append("")
    return lines


def manual_section() -> list[str]:
    lines = ["## Ручные примеры", ""]
    if not MANUAL_PATH.exists():
        lines.append("Таблица появится после `python eval.py --all`.")
        lines.append("")
        return lines
    text = MANUAL_PATH.read_text(encoding="utf-8").strip()
    if len(text) > 80000:
        text = text[:80000] + "\n\n... обрезано ..."
    lines.append(text)
    lines.append("")
    return lines


def render() -> str:
    lines = [
        "Числа ниже собраны из `outputs/runs/*/summary.json` и `outputs/eval/*/metrics.json`.",
        "Выводы по ним — в разделе «Выводы», его этот скрипт не заполняет.",
        "",
        "## Где считалось",
        "",
        hardware(first_hardware()),
        "",
    ]
    lines.extend(dataset_section())
    lines.extend(comparison_table())
    lines.extend(epoch_table("full_ft"))
    lines.extend(epoch_table("lora_baseline"))
    lines.extend(grid_table())
    lines.extend(figures())
    lines.extend(manual_section())
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    text = README.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit("README is missing RESULTS markers")
    pre, rest = text.split(START, 1)
    _old, post = rest.split(END, 1)
    updated = pre + START + "\n\n" + render() + "\n" + END + post
    README.write_text(updated, encoding="utf-8")
    print(f"updated {README}", flush=True)


if __name__ == "__main__":
    main()
