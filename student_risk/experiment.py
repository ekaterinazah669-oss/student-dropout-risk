"""Сравнение четырёх вариантов и CV только внутри разработческой части."""

from __future__ import annotations

import hashlib
import platform
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Event

import matplotlib
import numpy as np
import pandas as pd

from . import __version__
from .config import CLASS_NAMES, ExperimentConfig, MODEL_FILES, TEMPORAL_NOTE
from .data import check_cancelled, profile_dataset, read_dataset, validate_training_data
from .metrics import calculate_metrics
from .model import save_model
from .network import NeuralNetwork
from .plotting import save_class_distribution, save_comparison, save_confusion, save_history
from .preprocessing import Preprocessor
from .splitting import stratified_folds, stratified_split
from .storage import write_json


@dataclass(frozen=True)
class Candidate:
    name: str
    preprocessing: str
    hidden: tuple[int, ...]


CANDIDATES = (
    Candidate("numeric_linear", "numeric", ()),
    Candidate("numeric_mlp", "numeric", (64, 32)),
    Candidate("onehot_linear", "onehot", ()),
    Candidate("onehot_mlp", "onehot", (64, 32)),
)


def fit_candidate(
    frame, y, train, valid, candidate, config, epochs, cancel=None, progress=None, seed=None
):
    prep = Preprocessor(candidate.preprocessing).fit(frame.iloc[train])
    train_x = prep.transform(frame.iloc[train])
    valid_x = prep.transform(frame.iloc[valid])
    layers = [train_x.shape[1], *candidate.hidden, len(CLASS_NAMES)]
    model = NeuralNetwork(
        layers, config.seed if seed is None else seed, config.learning_rate, config.l2
    )
    for column, name in enumerate(prep.output_names):
        if name.endswith("=UNKNOWN"):
            model.weights[0][column, :] = 0.0
    model.fit(
        train_x,
        y[train],
        valid_x,
        y[valid],
        epochs=epochs,
        batch_size=config.batch_size,
        patience=config.patience,
        cancel=cancel,
        progress=progress,
    )
    return prep, model


def cross_validate(
    frame: pd.DataFrame,
    y: np.ndarray,
    development: np.ndarray,
    forbidden: np.ndarray,
    candidate: Candidate,
    config: ExperimentConfig,
    cancel=None,
    progress=None,
) -> dict:
    if np.intersect1d(development, forbidden).size:
        raise ValueError("Финальный тест не должен попадать в кросс-валидацию.")
    folds = stratified_folds(y[development], config.folds, config.seed)
    all_positions = np.arange(len(development))
    scores = []
    for fold_id, validation_positions in enumerate(folds):
        check_cancelled(cancel)
        available = np.setdiff1d(all_positions, validation_positions, assume_unique=True)
        train_sub, valid_sub, _ = stratified_split(
            y[development[available]], (0.85, 0.15, 0), config.seed + fold_id
        )
        train = development[available[train_sub]]
        valid = development[available[valid_sub]]
        heldout = development[validation_positions]
        if progress:
            progress(f"CV {candidate.name}: блок {fold_id + 1}/{config.folds}")
        prep, model = fit_candidate(
            frame,
            y,
            train,
            valid,
            candidate,
            config,
            config.cv_epochs,
            cancel=cancel,
            seed=config.seed + fold_id,
        )
        metrics = calculate_metrics(
            y[heldout], model.predict_proba(prep.transform(frame.iloc[heldout]))
        )
        scores.append(
            {
                "fold": fold_id + 1,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "dropout_recall": metrics["dropout_recall"],
                "train_indices": train.tolist(),
                "early_stopping_indices": valid.tolist(),
                "heldout_indices": heldout.tolist(),
                "encoded_features": len(prep.output_names),
                "epochs_completed": len(model.history["train_loss"]),
            }
        )
    result = {"folds": scores, "population": "development_only", "final_test_used": False}
    for name in ("accuracy", "macro_f1", "dropout_recall"):
        result[f"{name}_mean"] = float(np.mean([score[name] for score in scores]))
        result[f"{name}_std"] = float(np.std([score[name] for score in scores], ddof=1))
    return result


def run_experiment(
    data_path: Path | str,
    output_root: Path | str,
    config: ExperimentConfig | None = None,
    cancel: Event | None = None,
    progress=None,
) -> dict:
    config = config or ExperimentConfig()
    config.validate()
    started = time.perf_counter()
    frame = read_dataset(data_path)
    y = validate_training_data(frame)
    profile = profile_dataset(frame)
    train, valid, test = stratified_split(
        y,
        (
            config.train_ratio,
            config.validation_ratio,
            1 - config.train_ratio - config.validation_ratio,
        ),
        config.seed,
    )
    development = np.sort(np.concatenate([train, valid]))
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    run_name = (
        "run-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    )
    staging = Path(tempfile.mkdtemp(prefix=".incomplete-", dir=output_root))
    try:
        result = {
            "version": __version__,
            "experiment": "Классификация исходов обучения UCI 697",
            "config": config.to_dict(),
            "source_file": Path(data_path).name,
            "instances": len(frame),
            "features": 36,
            "classes": profile["classes"],
            "dataset_sha256": profile["sha256"],
            "splits": {
                "train": len(train),
                "validation": len(valid),
                "test": len(test),
                "development": len(development),
            },
            "protocol": {
                "selection_metric": "CV macro_f1_mean",
                "tie_break": "candidate_name_ascending",
                "preprocessing_fitted_on": "training_part_of_each_fold",
                "cross_validation_population": "train_plus_validation_only",
                "test_used_for_selection": False,
                "note": "Набор использовался в исходной версии. Новый тест изолирован внутри этого протокола; внешняя проверка не выполнена.",
            },
            "temporal_note": TEMPORAL_NOTE,
            "models": {},
            "cross_validation": {},
            "environment": {
                "python": platform.python_version(),
                "platform": platform.system(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "matplotlib": matplotlib.__version__,
            },
        }
        for candidate in CANDIDATES:
            result["cross_validation"][candidate.name] = cross_validate(
                frame, y, development, test, candidate, config, cancel, progress
            )
        # Selection is completed before any final-test prediction is computed.
        selected = sorted(
            CANDIDATES, key=lambda c: (-result["cross_validation"][c.name]["macro_f1_mean"], c.name)
        )[0].name
        result["selected_model"] = selected
        for candidate in CANDIDATES:
            check_cancelled(cancel)
            if progress:
                progress(f"Основное обучение: {candidate.name}")
            epochs = config.mlp_epochs if candidate.hidden else config.linear_epochs

            def epoch_progress(item, name=candidate.name):
                if progress:
                    progress(
                        f"{name}: эпоха {item['epoch']}/{item['max_epochs']}, val loss={item['validation_loss']:.4f}"
                    )

            prep, model = fit_candidate(
                frame, y, train, valid, candidate, config, epochs, cancel, epoch_progress
            )
            metrics = {
                "architecture": model.layer_sizes,
                "preprocessing": candidate.preprocessing,
                "file": MODEL_FILES[candidate.name],
                "encoded_features": len(prep.output_names),
                "epochs_completed": len(model.history["train_loss"]),
                "best_epoch": model.best_epoch,
            }
            for name, indices in (("train", train), ("validation", valid), ("test", test)):
                metrics[name] = calculate_metrics(
                    y[indices], model.predict_proba(prep.transform(frame.iloc[indices]))
                )
            result["models"][candidate.name] = metrics
            metadata = {
                "candidate": candidate.name,
                "dataset_sha256": profile["sha256"],
                "seed": config.seed,
                "selected_by_cv": candidate.name == selected,
                "fixed_test_indices": test.tolist(),
                "test_metrics": metrics["test"],
            }
            metadata["validation_indices"] = valid.tolist()
            save_model(staging / MODEL_FILES[candidate.name], model, prep, metadata)
            write_json(staging / f"{candidate.name}_history.json", model.history)
            if candidate.name == "onehot_mlp":
                save_history(model.history, staging / "training_history_mlp.png")
                save_confusion(
                    metrics["test"]["confusion_matrix"], staging / "confusion_matrix_mlp.png"
                )
        check_cancelled(cancel)
        result["training_seconds"] = time.perf_counter() - started
        result["run_directory"] = run_name
        write_json(staging / "experiment_results.json", result)
        write_json(staging / "dataset_profile.json", profile)
        write_json(
            staging / "split_indices.json",
            {
                "train": train.tolist(),
                "validation": valid.tolist(),
                "test": test.tolist(),
                "development": development.tolist(),
            },
        )
        save_comparison(result, staging / "model_comparison.png")
        save_class_distribution(result["classes"], staging / "class_distribution.png")
        manifest = {
            "version": __version__,
            "sha256": {
                file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                for file in sorted(staging.iterdir())
                if file.is_file()
            },
        }
        write_json(staging / "manifest.json", manifest)
        check_cancelled(cancel)
        published = output_root / run_name
        staging.rename(published)
        write_json(
            output_root / "latest_run.json", {"run_directory": run_name, "selected_model": selected}
        )
        if progress:
            progress(f"Эксперимент завершён: {run_name}")
        return result
    finally:
        if (
            staging.exists()
            and staging.resolve().parent == output_root
            and staging.name.startswith(".incomplete-")
        ):
            shutil.rmtree(staging)
