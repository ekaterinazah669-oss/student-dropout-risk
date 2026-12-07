"""Пакетный прогноз и необязательная оценка из командной строки."""

import argparse
import sys
from pathlib import Path

from student_risk.data import DataError, read_dataset, validate_target
from student_risk.metrics import calculate_metrics
from student_risk.model import SavedModel
from student_risk.storage import export_predictions, prediction_table, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="Применение модели к CSV / ZIP")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="CSV с оценками и предсказанным классом")
    parser.add_argument("--metrics", type=Path, help="JSON метрик, требует Target")
    args = parser.parse_args(argv)
    try:
        frame = read_dataset(args.data)
        model = SavedModel(args.model)
        if args.metrics:
            target = validate_target(frame)
        probabilities = model.predict_proba(frame)
        if args.output:
            export_predictions(args.output, frame, probabilities)
        if args.metrics:
            metrics = calculate_metrics(target, probabilities)
            write_json(
                args.metrics,
                {"evaluation_scope": "loaded_dataset_not_independent_test", "metrics": metrics},
            )
        print(prediction_table(frame, probabilities).head(10).to_string(index=False))
        print("Оценки softmax не являются откалиброванными вероятностями для другого вуза.")
        return 0
    except (DataError, ValueError, OSError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
