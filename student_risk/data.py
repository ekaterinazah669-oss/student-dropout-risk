"""Единое чтение, скачивание, проверка и описание данных для CLI и GUI."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from threading import Event
from typing import Callable

import numpy as np
import pandas as pd

from .config import BINARY_FEATURES, CATEGORICAL_FEATURES, CLASS_NAMES, FEATURES
from .config import MAX_ROWS, MAX_SOURCE_BYTES, PROJECT_ROOT, UCI_URL


class DataError(ValueError):
    """Входной файл не соответствует схеме учебного проекта."""


class OperationCancelled(RuntimeError):
    """Операция отменена пользователем; частичный результат не принимается."""


def check_cancelled(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise OperationCancelled("Операция отменена.")


def normalize_columns(columns) -> list[str]:
    names = [str(name).replace("\ufeff", "").strip() for name in columns]
    if any(not name for name in names):
        raise DataError("Обнаружено пустое название столбца.")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise DataError("Повторяющиеся столбцы: " + ", ".join(duplicates[:6]))
    return names


def parse_csv_bytes(content: bytes) -> pd.DataFrame:
    if not content or len(content) > MAX_SOURCE_BYTES:
        raise DataError("CSV пуст или превышает ограничение 25 МБ.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise DataError("Сохраните CSV в кодировке UTF-8.") from error
    try:
        dialect = csv.Sniffer().sniff(text[:16_384], delimiters=";,\t")
        reader = csv.reader(io.StringIO(text), delimiter=dialect.delimiter)
        header = next(reader)
        names = normalize_columns(header)
        if len(names) < 2:
            raise DataError(
                "Не удалось определить разделитель CSV: ожидается ;, запятая или табуляция."
            )
        frame = pd.read_csv(io.StringIO(text), sep=dialect.delimiter)
        frame.columns = names
    except (csv.Error, StopIteration, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise DataError("Не удалось разобрать структуру CSV.") from error
    if frame.empty:
        raise DataError("В таблице нет записей.")
    if len(frame) > MAX_ROWS:
        raise DataError(f"В учебной версии разрешено не более {MAX_ROWS} строк.")
    return frame


def read_dataset(path: Path | str) -> pd.DataFrame:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise DataError(f"Файл не найден: {path.name}")
    if path.stat().st_size > MAX_SOURCE_BYTES:
        raise DataError("Файл превышает ограничение 25 МБ.")
    if path.suffix.lower() == ".csv":
        return parse_csv_bytes(path.read_bytes())
    if path.suffix.lower() != ".zip":
        raise DataError("Поддерживаются только файлы CSV и ZIP.")
    try:
        with zipfile.ZipFile(path) as archive:
            members = [
                item
                for item in archive.infolist()
                if not item.is_dir() and item.filename.lower().endswith(".csv")
            ]
            if len(members) != 1:
                raise DataError(
                    "В ZIP должен находиться ровно один CSV; выберите нужный файл отдельно."
                )
            member = members[0]
            if member.flag_bits & 1:
                raise DataError("ZIP с паролем не поддерживается.")
            if member.file_size > MAX_SOURCE_BYTES:
                raise DataError("Распакованный CSV превышает 25 МБ.")
            with archive.open(member) as stream:
                content = stream.read(MAX_SOURCE_BYTES + 1)
        return parse_csv_bytes(content)
    except (zipfile.BadZipFile, RuntimeError, EOFError) as error:
        raise DataError("Архив ZIP повреждён или недоступен.") from error


def validate_features(frame: pd.DataFrame, names=FEATURES) -> np.ndarray:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise DataError("Для расчёта нужна непустая таблица.")
    if not frame.columns.is_unique:
        raise DataError("Названия столбцов не должны повторяться.")
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise DataError("В данных отсутствуют признаки: " + ", ".join(missing[:8]))
    try:
        values = (
            frame.loc[:, list(names)]
            .apply(pd.to_numeric, errors="raise")
            .to_numpy(dtype=np.float64)
        )
    except (ValueError, TypeError) as error:
        raise DataError(
            "Признаки должны содержать числа; текстовые значения не допускаются."
        ) from error
    bad = np.argwhere(~np.isfinite(values))
    if len(bad):
        row, col = bad[0]
        raise DataError(
            f"Пропуск, NaN или бесконечность: строка {row + 1}, признак «{names[col]}»."
        )
    for col, name in enumerate(names):
        column = values[:, col]
        if name in CATEGORICAL_FEATURES and not np.equal(column, np.floor(column)).all():
            raise DataError(f"Код категории «{name}» должен быть целым числом.")
        if name in BINARY_FEATURES and not np.isin(column, [0, 1]).all():
            raise DataError(f"Признак «{name}» должен принимать значения 0 или 1.")
        if name.startswith("Curricular units") and "(grade)" not in name:
            if (column < 0).any() or not np.equal(column, np.floor(column)).all():
                raise DataError(f"Количество «{name}» должно быть неотрицательным целым числом.")
    return values


def validate_target(frame: pd.DataFrame, class_names=CLASS_NAMES) -> np.ndarray:
    if frame.empty:
        raise DataError("В таблице нет записей.")
    if "Target" not in frame.columns:
        raise DataError("Для обучения и оценки качества нужен столбец Target.")
    if frame["Target"].isna().any():
        raise DataError("В столбце Target есть пропущенные значения.")
    labels = frame["Target"].astype(str).str.strip()
    mapping = {name: index for index, name in enumerate(class_names)}
    unknown = sorted(set(labels) - set(mapping))
    if unknown:
        raise DataError("Неизвестные классы Target: " + ", ".join(unknown[:6]))
    return labels.map(mapping).to_numpy(dtype=np.int64)


def validate_training_data(frame: pd.DataFrame) -> np.ndarray:
    validate_features(frame)
    target = validate_target(frame)
    counts = np.bincount(target, minlength=len(CLASS_NAMES))
    if (counts < 12).any():
        raise DataError(
            "Для разбиения и трёхблочной проверки нужно хотя бы 12 записей каждого класса."
        )
    return target


def download_dataset(
    destination: Path | str,
    url: str = UCI_URL,
    cancel: Event | None = None,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Скачивает во временный файл, проверяет CSV, затем атомарно заменяет цель."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise DataError("Для скачивания укажите полную HTTPS-ссылку на CSV или ZIP.")
    destination = Path(destination).expanduser().resolve()
    if destination.suffix.lower() not in {".zip", ".csv"}:
        raise DataError("Для скачивания выберите расширение .zip или .csv.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=".uci-", suffix=destination.suffix, dir=destination.parent
    )
    os.close(handle)
    temp = Path(temporary)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "StudentRiskEducational/2.0"})
        with urllib.request.urlopen(request, timeout=30) as response, temp.open("wb") as stream:
            if urllib.parse.urlparse(response.geturl()).scheme != "https":
                raise DataError("Сервер перенаправил запрос на незащищённую ссылку.")
            total = 0
            while True:
                check_cancelled(cancel)
                block = response.read(64 * 1024)
                if not block:
                    break
                total += len(block)
                if total > MAX_SOURCE_BYTES:
                    raise DataError("Загрузка превышает ограничение 25 МБ.")
                stream.write(block)
                if progress:
                    progress(f"Скачано {total // 1024} КБ")
        check_cancelled(cancel)
        frame = read_dataset(temp)
        validate_features(frame)
        check_cancelled(cancel)
        os.replace(temp, destination)
        return frame
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise DataError(f"Не удалось скачать набор: {error}") from error
    finally:
        temp.unlink(missing_ok=True)


def dataset_digest(frame: pd.DataFrame) -> str:
    ordered = frame.loc[:, list(FEATURES) + (["Target"] if "Target" in frame else [])]
    payload = ordered.to_csv(index=False, sep=";", lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def profile_dataset(frame: pd.DataFrame) -> dict:
    validate_features(frame)
    numeric = frame.loc[:, list(FEATURES)].astype(float)
    result = {
        "rows": len(frame),
        "features": len(FEATURES),
        "has_target": "Target" in frame,
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "sha256": dataset_digest(frame),
        "summary": numeric.describe().round(4).to_dict(),
    }
    if "Target" in frame:
        validate_target(frame)
        result["classes"] = {
            key: int((frame["Target"].astype(str).str.strip() == key).sum()) for key in CLASS_NAMES
        }
    return result


def russian_dictionary() -> dict[str, str]:
    path = PROJECT_ROOT / "data_dictionary_ru.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {
            row["original_name"]: row["russian_name"]
            for row in csv.DictReader(stream, delimiter=";")
        }


def category_labels() -> dict:
    path = PROJECT_ROOT / "data/category_labels_ru.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def display_record(record: pd.Series) -> list[tuple[str, str]]:
    names = russian_dictionary()
    labels = category_labels()
    result = []
    for name in FEATURES:
        value = record[name]
        key = str(int(float(value))) if float(value).is_integer() else str(value)
        description = labels.get(name, {}).get(key)
        shown = f"{description} (код {key})" if description else key
        result.append((names.get(name, name), shown))
    return result
