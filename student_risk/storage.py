"""Атомарная запись результатов, экспорт прогнозов и выбор завершённого запуска."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASS_NAMES
from .data import DataError
from .metrics import checked_probabilities


def write_json(path: Path | str, value: dict) -> None:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".json-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_latest_run(root: Path | str) -> Path:
    root = Path(root).resolve()
    try:
        marker = json.loads((root / "latest_run.json").read_text(encoding="utf-8"))
        run = (root / marker["run_directory"]).resolve()
        if run.parent != root or not run.is_dir():
            raise DataError("Недопустимый путь последнего эксперимента.")
        if not (run / "experiment_results.json").is_file():
            raise DataError("Эксперимент не завершён: нет итогового JSON.")
        return run
    except (OSError, KeyError, ValueError, TypeError) as error:
        raise DataError("Завершённый эксперимент не найден. Запустите обучение.") from error


def prediction_table(frame: pd.DataFrame, probabilities: np.ndarray) -> pd.DataFrame:
    probabilities = checked_probabilities(probabilities)
    if len(frame) != len(probabilities):
        raise DataError("Число прогнозов не совпадает с числом записей.")
    result = pd.DataFrame(
        {
            "row_number": np.arange(1, len(frame) + 1),
            "predicted_class": np.asarray(CLASS_NAMES)[probabilities.argmax(axis=1)],
        }
    )
    for i, name in enumerate(CLASS_NAMES):
        result[f"score_{name}"] = probabilities[:, i]
    if "Target" in frame:
        result["actual_class"] = frame["Target"].astype(str).str.strip().to_numpy()
    return result


def export_predictions(path: Path | str, frame: pd.DataFrame, probabilities: np.ndarray) -> None:
    result = prediction_table(frame, probabilities)
    path = Path(path).resolve()
    if path.suffix.lower() != ".csv":
        raise DataError("Для экспорта прогнозов выберите CSV.")
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".prediction-", suffix=".csv", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8-sig", newline="") as stream:
            result.to_csv(stream, index=False, sep=";", float_format="%.10f")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def verify_manifest(run: Path | str) -> dict:
    import hashlib

    run = Path(run).resolve()
    try:
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        checked = []
        for name, expected in manifest["sha256"].items():
            item = (run / name).resolve()
            if item.parent != run or not item.is_file():
                raise DataError(f"Не найден файл поставки: {name}")
            actual = hashlib.sha256(item.read_bytes()).hexdigest()
            if actual != expected:
                raise DataError(f"Контрольная сумма не совпала: {name}")
            checked.append(name)
        if not checked:
            raise DataError("Манифест не содержит файлов.")
        return {"verified": True, "files": checked}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise DataError(f"Ошибка проверки комплекта: {error}") from error
