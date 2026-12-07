"""Масштабирование чисел и one-hot кодирование без подглядывания в тест."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import CATEGORICAL_FEATURES, FEATURES
from .data import DataError, validate_features


@dataclass
class Preprocessor:
    mode: str = "onehot"

    def fit(self, frame: pd.DataFrame) -> "Preprocessor":
        if self.mode not in {"onehot", "numeric"}:
            raise DataError("Неизвестный способ подготовки данных.")
        values = validate_features(frame)
        self.feature_names = list(FEATURES)
        self.numeric_names = [
            name for name in FEATURES if self.mode == "numeric" or name not in CATEGORICAL_FEATURES
        ]
        self.categories = {}
        if self.mode == "onehot":
            for name in CATEGORICAL_FEATURES:
                self.categories[name] = sorted(frame[name].astype(float).unique().tolist())
        positions = [self.feature_names.index(name) for name in self.numeric_names]
        self.mean = values[:, positions].mean(axis=0)
        self.scale = values[:, positions].std(axis=0)
        self.scale[self.scale < 1e-12] = 1.0
        self.output_names = list(self.numeric_names)
        for name, categories in self.categories.items():
            self.output_names.extend(f"{name}={value:g}" for value in categories)
            self.output_names.append(f"{name}=UNKNOWN")
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "feature_names"):
            raise DataError("Преобразователь ещё не обучен.")
        values = validate_features(frame, self.feature_names)
        positions = [self.feature_names.index(name) for name in self.numeric_names]
        blocks = [(values[:, positions] - self.mean) / self.scale]
        for name, categories in self.categories.items():
            column = values[:, self.feature_names.index(name)]
            codes = np.asarray(categories, dtype=float)
            known = column[:, None] == codes[None, :]
            unknown = ~known.any(axis=1, keepdims=True)
            blocks.append(np.concatenate([known, unknown], axis=1).astype(float))
        result = np.concatenate(blocks, axis=1)
        if not np.isfinite(result).all():
            raise DataError("После преобразования получены недопустимые значения.")
        return result

    def unknown_categories(self, frame: pd.DataFrame) -> dict[str, int]:
        validate_features(frame, self.feature_names)
        return {
            name: int((~frame[name].astype(float).isin(categories)).sum())
            for name, categories in self.categories.items()
            if (~frame[name].astype(float).isin(categories)).any()
        }

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "feature_names": self.feature_names,
            "numeric_names": self.numeric_names,
            "categories": self.categories,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "output_names": self.output_names,
        }

    @classmethod
    def from_dict(cls, state: dict) -> "Preprocessor":
        result = cls(mode=state["mode"])
        if result.mode not in {"onehot", "numeric"} or state["feature_names"] != list(FEATURES):
            raise DataError("Схема преобразований модели не поддерживается.")
        result.feature_names = list(state["feature_names"])
        result.numeric_names = list(state["numeric_names"])
        expected = [
            n for n in FEATURES if result.mode == "numeric" or n not in CATEGORICAL_FEATURES
        ]
        if result.numeric_names != expected:
            raise DataError("Повреждён список числовых признаков модели.")
        result.categories = state["categories"]
        expected_keys = list(CATEGORICAL_FEATURES) if result.mode == "onehot" else []
        if list(result.categories) != expected_keys:
            raise DataError("Повреждён список категориальных признаков модели.")
        result.mean = np.asarray(state["mean"], dtype=float)
        result.scale = np.asarray(state["scale"], dtype=float)
        if result.mean.shape != (len(expected),) or result.scale.shape != result.mean.shape:
            raise DataError("Повреждены размеры параметров масштабирования.")
        if (
            not np.isfinite(result.mean).all()
            or not np.isfinite(result.scale).all()
            or (result.scale <= 0).any()
        ):
            raise DataError("Недопустимые параметры масштабирования.")
        expected_outputs = list(expected)
        for name, categories in result.categories.items():
            codes = np.asarray(categories, dtype=float)
            if codes.ndim != 1 or not len(codes) or len(codes) > 500:
                raise DataError("Повреждён список категорий.")
            if not np.isfinite(codes).all() or len(set(codes)) != len(codes):
                raise DataError("В категориях модели есть повторы или нечисловые значения.")
            expected_outputs.extend(f"{name}={value:g}" for value in codes)
            expected_outputs.append(f"{name}=UNKNOWN")
        if state["output_names"] != expected_outputs:
            raise DataError("Повреждён порядок преобразованных признаков.")
        result.output_names = expected_outputs
        return result
