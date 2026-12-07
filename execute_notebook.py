"""Выполняет ноутбук в отдельном ядре текущего Python и сохраняет реальные outputs."""

import json
import sys
import tempfile
from pathlib import Path


def main():
    try:
        import nbformat
        from nbclient import NotebookClient
        from jupyter_client import KernelManager
        from jupyter_client.kernelspec import KernelSpecManager
    except ImportError as error:
        raise SystemExit(
            "Установите зависимости: python -m pip install -r requirements-notebook.txt"
        ) from error
    root = Path(__file__).resolve().parent
    path = root / "student_dropout_analysis.ipynb"
    notebook = nbformat.read(path, as_version=4)
    with tempfile.TemporaryDirectory(prefix="student-risk-kernel-") as temporary:
        spec_root = Path(temporary)
        spec = spec_root / "student-risk-local"
        spec.mkdir()
        payload = {
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Project Python",
            "language": "python",
        }
        (spec / "kernel.json").write_text(json.dumps(payload), encoding="utf-8")
        manager = KernelManager(
            kernel_name="student-risk-local",
            kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(spec_root)]),
        )

        def progress(cell, cell_index, **kwargs):
            print(f"Ячейка {cell_index + 1}/{len(notebook.cells)}: {cell.cell_type}", flush=True)

        client = NotebookClient(
            notebook,
            km=manager,
            timeout=1800,
            resources={"metadata": {"path": str(root)}},
            on_cell_start=progress,
        )
        try:
            client.execute()
        except Exception as error:
            failed = root / "notebook_failed.ipynb"
            nbformat.write(notebook, failed)
            raise SystemExit(
                f"Выполнение остановлено: {error}\nПромежуточный результат: {failed.name}"
            ) from error
    notebook.metadata.setdefault("project", {})["executed_locally"] = True
    nbformat.write(notebook, path)
    print("Все ячейки выполнены; результаты сохранены в student_dropout_analysis.ipynb.")


if __name__ == "__main__":
    main()
