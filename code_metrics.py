"""Прозрачный подсчёт логических строк: без комментариев, docstring и разметки."""

import argparse
import ast
import io
import json
import tokenize
from pathlib import Path


def count_source(text: str) -> dict:
    tree = ast.parse(text)
    docstring_lines = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
        ):
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                docstring_lines.update(range(first.lineno, first.end_lineno + 1))
    logical = 0
    code_tokens = []
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.NEWLINE:
            meaningful = [
                item
                for item in code_tokens
                if item.type
                not in {tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT, tokenize.NL}
            ]
            if meaningful and any(
                item.type in {tokenize.NAME, tokenize.NUMBER, tokenize.STRING}
                for item in meaningful
            ):
                if not all(item.start[0] in docstring_lines for item in meaningful):
                    logical += 1
            code_tokens = []
        elif token.type != tokenize.NL:
            code_tokens.append(token)
    return {"physical_lines": len(text.splitlines()), "logical_lines": logical}


def project_metrics(root: Path) -> dict:
    root = Path(root).resolve()
    rows = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if any(
            part.startswith(".") or part in {"__pycache__", "venv", "env", "artifacts"}
            for part in relative.parts
        ):
            continue
        category = "tests" if "tests" in relative.parts else "application"
        if path.name == "code_metrics.py":
            category = "measurement_utility"
        counts = count_source(path.read_text(encoding="utf-8-sig"))
        rows.append({"path": relative.as_posix(), "category": category, **counts})
    totals = {}
    for category in {row["category"] for row in rows}:
        totals[category] = {
            key: sum(row[key] for row in rows if row["category"] == category)
            for key in ("physical_lines", "logical_lines")
        }
    notebooks = []
    for path in sorted(root.glob("*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = cell["source"]
            source = "".join(source) if isinstance(source, list) else source
            counts = count_source(source)
            notebooks.append({"path": path.name, "cell": i, **counts})
    totals["notebook_code"] = {
        key: sum(row[key] for row in notebooks) for key in ("physical_lines", "logical_lines")
    }
    return {
        "method": "Python logical NEWLINE tokens excluding comments, docstrings, empty and punctuation-only statements; JSON/Markdown are not counted",
        "python_files": rows,
        "notebook_cells": notebooks,
        "totals": totals,
        "note": "Использование инструмента не подтверждает личное авторство или знание кода; это количественная проверка по объявленному правилу.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = project_metrics(args.root)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(result["totals"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
