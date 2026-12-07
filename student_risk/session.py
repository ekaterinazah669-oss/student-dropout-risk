"""Согласованное состояние приложения: путь и данные заменяются одним объектом."""

from dataclasses import dataclass
from pathlib import Path
from threading import Event

import numpy as np
import pandas as pd

from .config import CLASS_LABELS, CLASS_NAMES, MODEL_FILES
from .data import (
    DataError,
    check_cancelled,
    download_dataset,
    profile_dataset,
    read_dataset,
    validate_target,
)
from .metrics import calculate_metrics
from .model import SavedModel
from .storage import read_latest_run


@dataclass(frozen=True)
class DatasetState:
    path: Path
    frame: pd.DataFrame
    profile: dict


@dataclass(frozen=True)
class ModelState:
    path: Path
    model: SavedModel


def prepare_dataset(path: Path | str, cancel: Event | None = None) -> DatasetState:
    check_cancelled(cancel)
    path = Path(path).expanduser().resolve()
    frame = read_dataset(path)
    profile = profile_dataset(frame)
    check_cancelled(cancel)
    return DatasetState(path, frame, profile)


def prepare_download(path: Path | str, cancel=None, progress=None) -> DatasetState:
    path = Path(path).expanduser().resolve()
    frame = download_dataset(path, cancel=cancel, progress=progress)
    check_cancelled(cancel)
    return DatasetState(path, frame, profile_dataset(frame))


def prepare_model(path: Path | str, cancel=None) -> ModelState:
    check_cancelled(cancel)
    model = SavedModel(path)
    check_cancelled(cancel)
    return ModelState(model.path, model)


class Session:
    def __init__(self):
        self.data: DatasetState | None = None
        self.saved: ModelState | None = None
        self.revision = 0
        self.last_probabilities: np.ndarray | None = None
        self.last_metrics: dict | None = None

    def set_dataset(self, state: DatasetState) -> None:
        if not isinstance(state, DatasetState):
            raise TypeError("Ожидается проверенное состояние набора данных.")
        self.data = state
        self._invalidate_results()

    def set_model(self, state: ModelState) -> None:
        if not isinstance(state, ModelState):
            raise TypeError("Ожидается проверенное состояние модели.")
        self.saved = state
        self._invalidate_results()

    def _invalidate_results(self) -> None:
        self.revision += 1
        self.last_probabilities = None
        self.last_metrics = None

    def reset(self) -> None:
        self.data = None
        self.saved = None
        self._invalidate_results()

    def require_ready(self) -> tuple[DatasetState, ModelState]:
        if self.data is None or self.saved is None:
            raise DataError("Сначала загрузите набор данных и сохранённую модель.")
        return self.data, self.saved

    def predict_row(self, row_number: str | int) -> dict:
        data, saved = self.require_ready()
        try:
            number = int(row_number)
        except (ValueError, TypeError) as error:
            raise DataError("Номер строки должен быть целым числом.") from error
        if number < 1 or number > len(data.frame):
            raise DataError(f"Введите номер строки от 1 до {len(data.frame)}.")
        probabilities = saved.model.predict_proba(data.frame.iloc[[number - 1]])[0]
        predicted = CLASS_NAMES[int(probabilities.argmax())]
        result = {
            "row_number": number,
            "predicted_class": predicted,
            "label": CLASS_LABELS[predicted],
            "scores": dict(zip(CLASS_NAMES, probabilities.tolist(), strict=True)),
        }
        if "Target" in data.frame:
            result["actual_class"] = str(data.frame.iloc[number - 1]["Target"]).strip()
        return result

    def evaluate(self, cancel=None, progress=None) -> tuple[np.ndarray, dict]:
        data, saved = self.require_ready()
        y = validate_target(data.frame)
        probabilities = saved.model.predict_proba(data.frame, cancel, progress)
        metrics = calculate_metrics(y, probabilities)
        return probabilities, metrics

    def predict_all(self, cancel=None, progress=None) -> np.ndarray:
        data, saved = self.require_ready()
        return saved.model.predict_proba(data.frame, cancel, progress)

    def accept_evaluation(self, probabilities: np.ndarray, metrics: dict, revision: int) -> None:
        if revision != self.revision:
            raise DataError("Данные или модель изменились во время расчёта. Повторите оценку.")
        self.last_probabilities = probabilities
        self.last_metrics = metrics

    def status(self) -> dict:
        return {
            "data_path": str(self.data.path) if self.data else None,
            "model_path": str(self.saved.path) if self.saved else None,
            "rows": len(self.data.frame) if self.data else 0,
            "revision": self.revision,
        }

    def model_summary(self) -> dict:
        if self.saved is None:
            raise DataError("Модель не выбрана.")
        result = self.saved.model.description()
        metadata = dict(result["metadata"])
        metadata["test_indices_count"] = len(metadata.pop("fixed_test_indices", []))
        metadata["validation_indices_count"] = len(metadata.pop("validation_indices", []))
        result["metadata"] = metadata
        return result

    @staticmethod
    def packaged_model(root: Path, candidate: str = "onehot_mlp") -> Path:
        run = read_latest_run(root / "artifacts")
        return run / MODEL_FILES[candidate]
