"""Автор: Захарова Екатерина Теймуразовна.

Тема: Разработка интеллектуальной системы прогнозирования риска отчисления
студентов на основе нейронной сети.
Формат NPZ: веса, схема преобразования и метаданные эксперимента.
"""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from pathlib import Path
from threading import Event

import numpy as np
import pandas as pd

from .config import CLASS_NAMES, MAX_MODEL_BYTES, TEMPORAL_NOTE
from .data import DataError, check_cancelled
from .network import NeuralNetwork
from .preprocessing import Preprocessor


def save_model(
    path: Path, network: NeuralNetwork, preprocessor: Preprocessor, metadata: dict
) -> None:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "format_version": 2,
        "layer_sizes": network.layer_sizes,
        "class_names": list(CLASS_NAMES),
        "preprocessor": preprocessor.to_dict(),
        "metadata": metadata,
        "temporal_note": TEMPORAL_NOTE,
    }
    payload = {"metadata_json": np.array(json.dumps(state, ensure_ascii=False))}
    for i, (weight, bias) in enumerate(zip(network.weights, network.biases, strict=True)):
        payload[f"weight_{i}"] = weight
        payload[f"bias_{i}"] = bias
    handle, temporary = tempfile.mkstemp(prefix=".model-", suffix=".npz", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            np.savez_compressed(stream, **payload)
        SavedModel(Path(temporary))
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class SavedModel:
    def __init__(self, path: Path | str):
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file() or self.path.stat().st_size > MAX_MODEL_BYTES:
            raise DataError("Модель не найдена или превышает ограничение 25 МБ.")
        try:
            with zipfile.ZipFile(self.path) as archive:
                if sum(member.file_size for member in archive.infolist()) > MAX_MODEL_BYTES:
                    raise DataError("Распакованная модель превышает 25 МБ.")
            with np.load(self.path, allow_pickle=False) as payload:
                if "metadata_json" not in payload:
                    raise DataError("Модель старого формата. Повторите обучение версией 2.0.")
                serialized = str(payload["metadata_json"].item())
                if len(serialized) > 2_000_000:
                    raise DataError("Метаданные модели слишком велики.")
                state = json.loads(serialized)
                if state["format_version"] != 2 or state["class_names"] != list(CLASS_NAMES):
                    raise DataError("Версия или классы модели не поддерживаются.")
                self.preprocessor = Preprocessor.from_dict(state["preprocessor"])
                self.layer_sizes = state["layer_sizes"]
                self.network = NeuralNetwork(self.layer_sizes)
                if self.layer_sizes[0] != len(self.preprocessor.output_names):
                    raise DataError("Число входов сети не соответствует преобразованиям.")
                for i, (inputs, outputs) in enumerate(
                    zip(self.layer_sizes[:-1], self.layer_sizes[1:], strict=True)
                ):
                    weight = np.asarray(payload[f"weight_{i}"], dtype=float)
                    bias = np.asarray(payload[f"bias_{i}"], dtype=float)
                    if weight.shape != (inputs, outputs) or bias.shape != (1, outputs):
                        raise DataError("Повреждены размеры весов или смещений модели.")
                    if not np.isfinite(weight).all() or not np.isfinite(bias).all():
                        raise DataError("В параметрах модели есть NaN или бесконечность.")
                    self.network.weights[i] = weight.copy()
                    self.network.biases[i] = bias.copy()
                self.metadata = state["metadata"]
                self.temporal_note = state["temporal_note"]
                self.feature_names = list(self.preprocessor.feature_names)
                self.class_names = list(CLASS_NAMES)
        except DataError:
            raise
        except (
            ValueError,
            KeyError,
            TypeError,
            OSError,
            zipfile.BadZipFile,
            OverflowError,
        ) as error:
            raise DataError("Файл модели повреждён или имеет неподдерживаемый формат.") from error

    def predict_proba(
        self,
        frame: pd.DataFrame,
        cancel: Event | None = None,
        progress=None,
        batch_size: int = 2048,
    ) -> np.ndarray:
        if batch_size < 1:
            raise DataError("Размер пакета прогноза должен быть положительным.")
        values = self.preprocessor.transform(frame)
        results = []
        for start in range(0, len(values), batch_size):
            check_cancelled(cancel)
            results.append(self.network.predict_proba(values[start : start + batch_size]))
            if progress:
                progress(
                    f"Обработано {min(start + batch_size, len(values))} из {len(values)} строк"
                )
        check_cancelled(cancel)
        return np.concatenate(results)

    def description(self) -> dict:
        return {
            "file": self.path.name,
            "architecture": self.layer_sizes,
            "preprocessing": self.preprocessor.mode,
            "input_features": len(self.feature_names),
            "encoded_features": len(self.preprocessor.output_names),
            "classes": self.class_names,
            "metadata": self.metadata,
            "temporal_note": self.temporal_note,
        }
