"""Отчёт о проблемах таблицы без молчаливого исправления исходных данных."""

from collections import Counter

import numpy as np
import pandas as pd

from .config import BINARY_FEATURES, CATEGORICAL_FEATURES, CLASS_NAMES, FEATURES


def inspect_quality(frame: pd.DataFrame, maximum_details=500) -> dict:
    if maximum_details < 1:
        raise ValueError("Лимит подробностей должен быть положительным.")
    counts = Counter()
    details = []

    def add(code, message, row=None, column=None):
        counts[code] += 1
        if len(details) < maximum_details:
            details.append({"code": code, "message": message, "row_number": row, "column": column})

    if not len(frame):
        add("empty", "В таблице нет записей.")
    for name in frame.columns[frame.columns.duplicated()].unique():
        add("duplicate_column", "Повторяется название столбца.", column=str(name))
    for name in FEATURES:
        if name not in frame.columns:
            add("missing_column", "Отсутствует обязательный признак.", column=name)
    if frame.columns.is_unique:
        for name in FEATURES:
            if name not in frame:
                continue
            source = frame[name]
            numeric = pd.to_numeric(source, errors="coerce")
            values = numeric.to_numpy(dtype=float)
            missing = source.isna().to_numpy()
            not_numeric = numeric.isna().to_numpy() & ~missing
            infinite = np.isinf(values)
            for index in np.flatnonzero(missing):
                add(
                    "missing_value",
                    "Заполните или удалите запись по согласованному правилу.",
                    int(index + 1),
                    name,
                )
            for index in np.flatnonzero(not_numeric):
                add("not_numeric", "Текст вместо числового значения.", int(index + 1), name)
            for index in np.flatnonzero(infinite):
                add("infinite", "Бесконечность недопустима.", int(index + 1), name)
            finite = np.isfinite(values)
            if name in CATEGORICAL_FEATURES:
                mask = finite & (values != np.floor(values))
                for index in np.flatnonzero(mask):
                    add(
                        "fractional_category",
                        "Код категории должен быть целым.",
                        int(index + 1),
                        name,
                    )
            if name in BINARY_FEATURES:
                for index in np.flatnonzero(finite & ~np.isin(values, [0, 1])):
                    add("invalid_binary", "Ожидается 0 или 1.", int(index + 1), name)
            if name.startswith("Curricular units") and "(grade)" not in name:
                for index in np.flatnonzero(finite & ((values < 0) | (values != np.floor(values)))):
                    add(
                        "invalid_count",
                        "Ожидается неотрицательное целое количество.",
                        int(index + 1),
                        name,
                    )
        if "Target" in frame:
            target = frame["Target"]
            known = target.astype(str).str.strip().isin(CLASS_NAMES)
            for index in np.flatnonzero(~known.to_numpy()):
                add(
                    "invalid_target",
                    "Используйте Dropout, Enrolled или Graduate.",
                    int(index + 1),
                    "Target",
                )
    present = set(frame.columns)
    extras = [str(column) for column in frame if column not in FEATURES and column != "Target"]
    return {
        "rows": len(frame),
        "columns": len(frame.columns),
        "valid_for_prediction": not bool(counts),
        "target_present": "Target" in present,
        "issues_total": sum(counts.values()),
        "issue_counts": dict(counts),
        "details": details,
        "details_truncated": sum(counts.values()) > len(details),
        "extra_columns_ignored_by_model": extras,
        "policy": "Данные не изменялись. Пропуски автоматически не заполняются.",
    }


def numeric_overview(frame: pd.DataFrame) -> list[dict]:
    rows = []
    for name in FEATURES:
        if name not in frame:
            continue
        numeric = pd.to_numeric(frame[name], errors="coerce")
        numeric = numeric[np.isfinite(numeric)]
        if not len(numeric):
            continue
        q1, median, q3 = numeric.quantile([0.25, 0.5, 0.75])
        spread = q3 - q1
        outliers = (numeric < q1 - 1.5 * spread) | (numeric > q3 + 1.5 * spread)
        rows.append(
            {
                "feature": name,
                "observations": len(numeric),
                "unique": int(numeric.nunique()),
                "mean": float(numeric.mean()),
                "std": float(numeric.std(ddof=0)),
                "min": float(numeric.min()),
                "q1": float(q1),
                "median": float(median),
                "q3": float(q3),
                "max": float(numeric.max()),
                "iqr_outliers": int(outliers.sum()) if name not in CATEGORICAL_FEATURES else None,
            }
        )
    return rows


def format_quality(report: dict) -> str:
    state = "соответствует схеме" if report["valid_for_prediction"] else "требует исправления"
    lines = [
        f"Таблица {state}.",
        f"Строк: {report['rows']}, столбцов: {report['columns']}",
        f"Найдено проблем: {report['issues_total']}",
    ]
    for item in report["details"]:
        where = f"Строка {item['row_number']}, " if item["row_number"] else ""
        where += f"{item['column']}: " if item["column"] else ""
        lines.append(where + item["message"])
    if report["details_truncated"]:
        lines.append("Показана только часть проблем; полный счётчик приведён выше.")
    if not report["target_present"]:
        lines.append(
            "Target отсутствует: прогноз разрешён, обучение и оценка качества требуют Target."
        )
    lines.append(report["policy"])
    return "\n".join(lines)
