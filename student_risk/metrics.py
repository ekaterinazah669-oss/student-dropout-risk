"""Метрики многоклассовой классификации с проверкой входных массивов."""

import numpy as np

from .config import CLASS_NAMES
from .data import DataError


def checked_probabilities(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 2 or not len(values) or values.shape[1] != len(CLASS_NAMES):
        raise DataError("Ожидается непустая матрица оценок трёх классов.")
    if not np.isfinite(values).all():
        raise DataError("В оценках модели есть NaN или бесконечность.")
    if (values < 0).any() or (values > 1).any():
        raise DataError("Оценки классов должны находиться между 0 и 1.")
    if not np.allclose(values.sum(axis=1), 1.0, rtol=0, atol=1e-8):
        raise DataError("Сумма оценок классов должна равняться единице.")
    return values


def checked_target(target: np.ndarray, rows: int) -> np.ndarray:
    target = np.asarray(target)
    if target.ndim != 1 or len(target) != rows:
        raise DataError("Размер целевого вектора не совпадает с числом прогнозов.")
    if not np.issubdtype(target.dtype, np.integer) or not np.isin(target, np.arange(3)).all():
        raise DataError("Целевой вектор должен содержать индексы классов 0, 1, 2.")
    return target


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_pred = np.asarray(y_pred)
    checked_target(y_true, len(y_pred))
    checked_target(y_pred, len(y_pred))
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def calculate_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict:
    probabilities = checked_probabilities(probabilities)
    y_true = checked_target(y_true, len(probabilities))
    predictions = probabilities.argmax(axis=1)
    matrix = confusion_matrix(y_true, predictions)
    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        tp = int(matrix[i, i])
        predicted = int(matrix[:, i].sum())
        actual = int(matrix[i].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1, "support": actual}
    selected = np.clip(probabilities[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return {
        "instances": len(y_true),
        "accuracy": float((predictions == y_true).mean()),
        "macro_f1": float(np.mean([m["f1"] for m in per_class.values()])),
        "dropout_recall": per_class["Dropout"]["recall"],
        "log_loss": float(-np.log(selected).mean()),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
    }


def format_metrics(metrics: dict) -> str:
    lines = [
        f"Записей: {metrics['instances']}",
        f"Accuracy: {metrics['accuracy']:.2%}",
        f"Macro F1: {metrics['macro_f1']:.4f}",
        f"Recall Dropout: {metrics['dropout_recall']:.2%}",
        f"Log loss: {metrics['log_loss']:.4f}",
        "",
        "Класс         Precision  Recall     F1         N",
    ]
    for name, result in metrics["per_class"].items():
        lines.append(
            f"{name:12}  {result['precision']:9.3f}  {result['recall']:6.3f}  {result['f1']:6.3f}  {result['support']:5}"
        )
    lines.extend(["", "Матрица ошибок (строки — факт, столбцы — прогноз):"])
    lines.extend(" ".join(f"{number:6}" for number in row) for row in metrics["confusion_matrix"])
    return "\n".join(lines)
