"""Execute the homework notebook and keep its outputs.

The last cell opens an ipywidgets chat. It needs a browser frontend and is not
part of the submission, so a headless run skips it and restores the source.
"""

import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "sft_function_calling_hw_student.ipynb"
SKIP_MARK = "launch_chat("


def cell_source(cell) -> str:
    source = cell.source
    return source if isinstance(source, str) else "".join(source)


def main() -> None:
    os.chdir(ROOT)
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    skipped = []
    for cell in notebook.cells:
        source = cell_source(cell)
        if cell.cell_type == "code" and SKIP_MARK in source:
            skipped.append((cell, source))
            cell.source = (
                "# Интерактивный чат пропускается при безголовом прогоне.\n"
                "# Откройте ноутбук в Jupyter и выполните эту ячейку отдельно.\n"
            )

    client = NotebookClient(
        notebook,
        timeout=3600,
        kernel_name="seminar-sft",
        resources={"metadata": {"path": str(ROOT)}},
    )
    error = None
    try:
        print(f"executing {NOTEBOOK.name}", flush=True)
        client.execute()
    except Exception as exc:
        error = exc
    finally:
        for cell, source in skipped:
            cell.source = source
            cell.outputs = []
            cell.execution_count = None
        nbformat.write(notebook, NOTEBOOK)

    if error is not None:
        print(f"notebook failed: {error}", file=sys.stderr)
        print(f"partial outputs saved to {NOTEBOOK}", file=sys.stderr)
        raise SystemExit(1)

    results = ROOT / "outputs" / "eval_results.csv"
    if not results.is_file():
        print(f"notebook finished, but {results} was not written", file=sys.stderr)
        raise SystemExit(1)
    print(f"done: {results}")


if __name__ == "__main__":
    main()
