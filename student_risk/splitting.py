"""Стратифицированные разбиения и явная проверка отсутствия пересечений."""

import numpy as np

from .data import DataError


def stratified_split(y: np.ndarray, ratios=(0.70, 0.15, 0.15), seed: int = 42):
    if len(ratios) != 3 or any(r < 0 for r in ratios) or not np.isclose(sum(ratios), 1):
        raise DataError("Доли разбиения должны быть неотрицательными и давать сумму 1.")
    rng = np.random.default_rng(seed)
    parts = [[], [], []]
    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)
        first = int(round(len(indices) * ratios[0]))
        second = int(round(len(indices) * ratios[1]))
        parts[0].extend(indices[:first])
        parts[1].extend(indices[first : first + second])
        parts[2].extend(indices[first + second :])
    result = []
    for values in parts:
        array = np.asarray(values, dtype=int)
        rng.shuffle(array)
        result.append(array)
    verify_partition(result, len(y))
    for ratio, indices in zip(ratios, result, strict=True):
        if ratio > 0 and not len(indices):
            raise DataError("Для указанного разбиения недостаточно записей.")
    return tuple(result)


def verify_partition(parts, size: int) -> None:
    combined = np.concatenate(parts)
    if len(combined) != size or len(np.unique(combined)) != size:
        raise DataError("Части разбиения пересекаются или не покрывают набор.")
    if not np.array_equal(np.sort(combined), np.arange(size)):
        raise DataError("В разбиении есть недопустимые индексы.")


def stratified_folds(y: np.ndarray, folds: int = 3, seed: int = 42):
    if folds < 2 or any(np.sum(y == label) < folds for label in np.unique(y)):
        raise DataError("Для каждого блока нужны наблюдения всех классов.")
    rng = np.random.default_rng(seed)
    parts = [[] for _ in range(folds)]
    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)
        for i, block in enumerate(np.array_split(indices, folds)):
            parts[i].extend(block.tolist())
    result = [np.asarray(sorted(part), dtype=int) for part in parts]
    verify_partition(result, len(y))
    return result
