"""Автономный HTML-отчёт диагностики без внешних сетевых ресурсов."""

from datetime import datetime, timezone
from html import escape
from pathlib import Path
import os
import tempfile

from .config import CLASS_LABELS, CLASS_NAMES, TEMPORAL_NOTE
from .quality import inspect_quality, numeric_overview


def _number(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _table(headers, rows):
    heading = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    content = []
    for row in rows:
        cells = "".join(f"<td>{escape(_number(value))}</td>" for value in row)
        content.append("<tr>" + cells + "</tr>")
    return (
        "<div class='scroll'><table><thead><tr>"
        + heading
        + "</tr></thead><tbody>"
        + "".join(content)
        + "</tbody></table></div>"
    )


def _matrix_svg(matrix):
    maximum = max(max(row) for row in matrix)
    parts = ["<svg viewBox='0 0 600 340' role='img' aria-label='Матрица ошибок'>"]
    for col, name in enumerate(CLASS_NAMES):
        parts.append(
            f"<text x='{220 + 100 * col}' y='30' text-anchor='middle'>{escape(name)}</text>"
        )
    for row, name in enumerate(CLASS_NAMES):
        parts.append(f"<text x='165' y='{95 + 90 * row}' text-anchor='end'>{escape(name)}</text>")
        for col, count in enumerate(matrix[row]):
            fraction = count / maximum if maximum else 0
            color = int(245 - 140 * fraction)
            x, y = 175 + 100 * col, 50 + 90 * row
            parts.append(
                f"<rect x='{x}' y='{y}' width='95' height='85' fill='rgb({color},{min(color + 20, 255)},245)'/>"
            )
            parts.append(
                f"<text x='{x + 47}' y='{y + 48}' text-anchor='middle'>{int(count)}</text>"
            )
    parts.append(
        "<text x='320' y='330' text-anchor='middle'>Столбцы — прогноз; строки — фактический класс</text></svg>"
    )
    return "".join(parts)


def analysis_html(frame, model_description, diagnostics):
    metrics = diagnostics["metrics"]
    quality = inspect_quality(frame)
    sections = []
    overview = [
        ("Записей", len(frame)),
        ("Модель", model_description["file"]),
        ("Архитектура", "–".join(map(str, model_description["architecture"]))),
        ("Подготовка", model_description["preprocessing"]),
        ("Accuracy", metrics["accuracy"]),
        ("Macro F1", metrics["macro_f1"]),
        ("Recall Dropout", metrics["dropout_recall"]),
        ("Log loss", metrics["log_loss"]),
    ]
    sections.append("<h2>Таблица и модель</h2>" + _table(["Показатель", "Значение"], overview))
    sections.append(
        "<p>Метрики рассчитаны на загруженной таблице. Она может включать обучающие наблюдения; это не независимый финальный тест.</p>"
    )
    rows = [
        [CLASS_LABELS[name], values["precision"], values["recall"], values["f1"], values["support"]]
        for name, values in metrics["per_class"].items()
    ]
    sections.append(
        "<h2>Ошибки классификации</h2>" + _table(["Класс", "Precision", "Recall", "F1", "N"], rows)
    )
    sections.append(_matrix_svg(metrics["confusion_matrix"]))
    intervals = diagnostics.get("confidence_intervals")
    if intervals:
        rows = [
            [name, row["estimate"], row["lower"], row["upper"]]
            for name, row in intervals["intervals"].items()
        ]
        sections.append(
            "<h2>Условные интервалы 95 %</h2>"
            + _table(["Метрика", "Оценка", "Нижняя", "Верхняя"], rows)
        )
        sections.append("<p>" + escape(intervals["scope"]) + "</p>")
    threshold = diagnostics["threshold_analysis"]
    rows = [
        [
            r["threshold"],
            r["precision"],
            r["recall"],
            r["f1"],
            r["false_positive"],
            r["false_negative"],
        ]
        for r in threshold["rows"]
    ]
    sections.append(
        "<h2>Пороги оценки Dropout</h2>"
        + _table(["Порог", "Precision", "Recall", "F1", "Ложные тревоги", "Пропуски"], rows)
    )
    sections.append("<p>" + escape(threshold["scope"]) + "</p>")
    groups = diagnostics["subgroups"]
    rows = [
        [r["group"], r["instances"], r.get("accuracy"), r.get("macro_f1"), r.get("dropout_recall")]
        for r in groups["groups"]
    ]
    sections.append(
        "<h2>Описательные оценки по группам</h2>"
        + _table(["Группа", "N", "Accuracy", "Macro F1", "Recall Dropout"], rows)
    )
    sections.append(
        "<p>" + escape(groups["scope"]) + " Для малых групп метрики не публикуются.</p>"
    )
    errors = diagnostics["errors"]
    rows = [
        [r["row_number"], r["actual_class"], r["predicted_class"], r["max_score"]]
        for r in errors["rows"]
    ]
    sections.append(
        f"<h2>Ошибочные ответы: {errors['errors_total']}</h2>"
        + _table(["Строка", "Факт", "Прогноз", "Максимальная оценка"], rows)
    )
    sections.append("<p>" + escape(errors["scope"]) + "</p>")
    sections.append(
        "<h2>Качество входных данных</h2>"
        + _table(
            ["Показатель", "Значение"],
            [
                ["Ошибок схемы и значений", quality["issues_total"]],
                ["Target есть", quality["target_present"]],
            ],
        )
    )
    rows = [
        [r["feature"], r["min"], r["median"], r["max"], r["iqr_outliers"]]
        for r in numeric_overview(frame)
    ]
    sections.append(
        _table(["Признак", "Минимум", "Медиана", "Максимум", "За пределами 1,5 IQR"], rows)
    )
    sections.append(
        "<p>Выбросы по IQR — диагностический признак, а не указание автоматически удалять наблюдения.</p>"
    )
    date = datetime.now(timezone.utc).isoformat(timespec="seconds")
    css = "body{max-width:1080px;margin:32px auto;padding:0 20px;font:16px/1.5 Arial;color:#172538}h1,h2{color:#254c75}table{border-collapse:collapse;width:100%;margin:12px 0}th,td{border:1px solid #cdd7e0;padding:7px;text-align:left}th{background:#edf3f8}.scroll{overflow:auto}svg{max-width:650px;font:14px Arial}.note{border-left:4px solid #527aa5;padding:12px;background:#f3f6fa}@media print{body{margin:0}table{font-size:11px}h2{break-after:avoid}}"
    return (
        "<!doctype html><html lang='ru'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Диагностика модели UCI 697</title><style>" + css + "</style></head><body>"
        "<h1>Диагностика классификации исходов обучения</h1><p>Учебный проект Захаровой Екатерины Теймуразовны.</p>"
        "<p>Создано UTC: "
        + escape(date)
        + "</p><p class='note'>"
        + escape(TEMPORAL_NOTE)
        + "</p>"
        + "".join(sections)
        + "</body></html>"
    )


def export_analysis_html(path, frame, model_description, diagnostics):
    path = Path(path).resolve()
    if path.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("Для отчёта выберите расширение .html.")
    path.parent.mkdir(parents=True, exist_ok=True)
    content = analysis_html(frame, model_description, diagnostics)
    handle, temporary = tempfile.mkstemp(prefix=".analysis-", suffix=".html", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
