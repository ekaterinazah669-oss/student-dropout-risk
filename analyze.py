"""Диагностика модели из командной строки и автономный отчёт HTML."""

import argparse
import json
import sys
from pathlib import Path

from student_risk.analysis import diagnose_predictions, permutation_importance
from student_risk.data import DataError, dataset_digest, read_dataset, validate_target
from student_risk.model import SavedModel
from student_risk.reporting import export_analysis_html
from student_risk.storage import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="Анализ ошибок классификации UCI 697")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--importance-validation",
        action="store_true",
        help="Дополнительно оценить важность только на сохранённой валидационной части",
    )
    args = parser.parse_args(argv)
    try:
        frame = read_dataset(args.data)
        validate_target(frame)
        model = SavedModel(args.model)
        if args.importance_validation and dataset_digest(frame) != model.metadata.get(
            "dataset_sha256"
        ):
            raise DataError("Для важности откройте исходный набор обученной модели.")
        probabilities = model.predict_proba(frame)
        diagnostics = diagnose_predictions(
            frame, probabilities, progress=lambda message: print(message, flush=True)
        )
        args.output.mkdir(parents=True, exist_ok=True)
        if args.importance_validation:
            indices = model.metadata.get("validation_indices")
            if not indices:
                raise DataError(
                    "В модели нет индексов валидации. Повторите обучение текущей версией."
                )
            importance = permutation_importance(
                model, frame.iloc[indices], progress=lambda message: print(message, flush=True)
            )
            write_json(args.output / "permutation_importance_validation.json", importance)
        write_json(args.output / "prediction_diagnostics.json", diagnostics)
        export_analysis_html(
            args.output / "prediction_diagnostics.html", frame, model.description(), diagnostics
        )
        print(json.dumps(diagnostics["metrics"], ensure_ascii=False, indent=2))
        print("Метрики относятся к загруженной таблице; она может включать обучающие наблюдения.")
        return 0
    except (DataError, OSError, ValueError) as error:
        print(f"Ошибка анализа: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
