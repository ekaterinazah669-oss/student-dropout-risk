"""Диагностика оценок, ошибок, устойчивости метрик и важности входных полей."""

from __future__ import annotations

from threading import Event

import numpy as np
import pandas as pd

from .config import CLASS_NAMES
from .data import DataError, check_cancelled, validate_features, validate_target
from .metrics import calculate_metrics, checked_probabilities, checked_target


def confidence_intervals(y_true, probabilities, repeats=300, seed=42, cancel=None, progress=None):
    """Стратифицированный bootstrap фиксированных прогнозов, без переобучения."""
    p = checked_probabilities(probabilities)
    y = checked_target(y_true, len(p))
    if not isinstance(repeats, int) or not 50 <= repeats <= 5000:
        raise DataError("Число bootstrap-повторов должно находиться между 50 и 5000.")
    if len(y) < 30:
        raise DataError("Для интервалов нужно хотя бы 30 размеченных наблюдений.")
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == label) for label in np.unique(y)]
    names = ("accuracy", "macro_f1", "dropout_recall", "log_loss")
    samples = {name: [] for name in names}
    for iteration in range(repeats):
        check_cancelled(cancel)
        indices = np.concatenate(
            [rng.choice(group, size=len(group), replace=True) for group in groups]
        )
        metrics = calculate_metrics(y[indices], p[indices])
        for name in names:
            samples[name].append(metrics[name])
        if progress and (iteration + 1) % 50 == 0:
            progress(f"Bootstrap: {iteration + 1}/{repeats}")
    point = calculate_metrics(y, p)
    intervals = {}
    for name in names:
        lower, upper = np.quantile(samples[name], [0.025, 0.975])
        intervals[name] = {"estimate": point[name], "lower": float(lower), "upper": float(upper)}
    return {
        "method": "stratified_percentile_bootstrap",
        "confidence": 0.95,
        "repeats": repeats,
        "seed": seed,
        "instances": len(y),
        "intervals": intervals,
        "scope": "Условные интервалы для фиксированной модели и данной выборки; не учитывают переобучение и смену вуза.",
    }


def dropout_thresholds(y_true, probabilities, thresholds=None):
    p = checked_probabilities(probabilities)
    y = checked_target(y_true, len(p))
    thresholds = (
        np.linspace(0.05, 0.95, 19) if thresholds is None else np.asarray(thresholds, dtype=float)
    )
    if thresholds.ndim != 1 or not len(thresholds) or not np.isfinite(thresholds).all():
        raise DataError("Пороги должны быть непустым вектором конечных чисел.")
    if (thresholds < 0).any() or (thresholds > 1).any():
        raise DataError("Порог должен находиться в интервале [0; 1].")
    actual = y == CLASS_NAMES.index("Dropout")
    result = []
    for threshold in thresholds:
        predicted = p[:, 0] >= threshold
        tp = int(np.sum(actual & predicted))
        fp = int(np.sum(~actual & predicted))
        fn = int(np.sum(actual & ~predicted))
        tn = int(np.sum(~actual & ~predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result.append(
            {
                "threshold": float(threshold),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "true_negative": tn,
                "flagged": int(predicted.sum()),
            }
        )
    return {
        "positive_class": "Dropout",
        "rows": result,
        "scope": "Описательный анализ. Порог не выбирается автоматически и не меняет модель; подбор выполняют на валидации.",
    }


def error_records(frame: pd.DataFrame, probabilities: np.ndarray, limit=100):
    p = checked_probabilities(probabilities)
    y = validate_target(frame)
    if len(y) != len(p):
        raise DataError("Число прогнозов не соответствует таблице.")
    predicted = p.argmax(axis=1)
    indices = np.flatnonzero(predicted != y)
    confidence = p[indices, predicted[indices]]
    ordered = indices[np.argsort(-confidence, kind="stable")]
    result = []
    for index in ordered[:limit]:
        result.append(
            {
                "row_number": int(index + 1),
                "actual_class": CLASS_NAMES[int(y[index])],
                "predicted_class": CLASS_NAMES[int(predicted[index])],
                "max_score": float(p[index, predicted[index]]),
                "dropout_score": float(p[index, 0]),
            }
        )
    return {
        "errors_total": int(len(indices)),
        "shown": len(result),
        "rows": result,
        "scope": "Номера относятся к загруженной таблице; они не являются идентификаторами студентов.",
    }


def subgroup_metrics(frame: pd.DataFrame, probabilities: np.ndarray, minimum=30):
    p = checked_probabilities(probabilities)
    y = validate_target(frame)
    validate_features(frame)
    if len(y) != len(p):
        raise DataError("Число прогнозов не соответствует таблице.")
    if minimum < 5:
        raise DataError("Минимальный размер группы должен быть не меньше пяти.")
    ages = frame["Age at enrollment"].astype(float).to_numpy()
    groups = {
        "Gender=0": frame["Gender"].astype(float).to_numpy() == 0,
        "Gender=1": frame["Gender"].astype(float).to_numpy() == 1,
        "Возраст до 21": ages < 21,
        "Возраст 21–29": (ages >= 21) & (ages < 30),
        "Возраст от 30": ages >= 30,
    }
    result = []
    for name, mask in groups.items():
        count = int(mask.sum())
        row = {"group": name, "instances": count, "reported": count >= minimum}
        if count >= minimum:
            metrics = calculate_metrics(y[mask], p[mask])
            row.update({name: metrics[name] for name in ("accuracy", "macro_f1", "dropout_recall")})
        result.append(row)
    return {
        "groups": result,
        "minimum_group_size": minimum,
        "scope": "Описательная проверка ошибок по группам. Не доказывает справедливость модели или причинные зависимости.",
    }


def permutation_importance(
    model, frame, repeats=3, seed=42, cancel: Event | None = None, progress=None
):
    """Уменьшение Macro F1 при перестановке поля. Использовать на валидации."""
    y = validate_target(frame)
    validate_features(frame)
    if repeats < 1 or repeats > 30:
        raise DataError("Для важности признаков задайте от 1 до 30 повторов.")
    baseline = calculate_metrics(y, model.predict_proba(frame))["macro_f1"]
    rng = np.random.default_rng(seed)
    rows = []
    for position, name in enumerate(model.feature_names):
        check_cancelled(cancel)
        drops = []
        for _ in range(repeats):
            check_cancelled(cancel)
            permuted = frame.copy()
            values = frame[name].to_numpy().copy()
            rng.shuffle(values)
            permuted.loc[:, name] = values
            score = calculate_metrics(y, model.predict_proba(permuted, cancel))["macro_f1"]
            drops.append(baseline - score)
        rows.append(
            {
                "feature": name,
                "macro_f1_decrease": float(np.mean(drops)),
                "std": float(np.std(drops, ddof=1)) if repeats > 1 else 0.0,
            }
        )
        if progress:
            progress(f"Важность признаков: {position + 1}/{len(model.feature_names)}")
    rows.sort(key=lambda row: (-row["macro_f1_decrease"], row["feature"]))
    return {
        "baseline_macro_f1": baseline,
        "repeats": repeats,
        "seed": seed,
        "rows": rows,
        "scope": "Важность для данной модели и выборки, а не причинный эффект. Коррелирующие поля могут заменять друг друга.",
    }


def diagnose_predictions(frame, probabilities, cancel=None, progress=None):
    target = validate_target(frame)
    probabilities = checked_probabilities(probabilities)
    check_cancelled(cancel)
    result = {
        "metrics": calculate_metrics(target, probabilities),
        "threshold_analysis": dropout_thresholds(target, probabilities),
        "errors": error_records(frame, probabilities),
        "subgroups": subgroup_metrics(frame, probabilities),
    }
    if len(frame) >= 30:
        result["confidence_intervals"] = confidence_intervals(
            target, probabilities, cancel=cancel, progress=progress
        )
    return result
