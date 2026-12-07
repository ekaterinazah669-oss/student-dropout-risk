"""Запуск воспроизводимого эксперимента без открытия графического интерфейса."""

import argparse
import json
import sys
from pathlib import Path

from student_risk.config import ExperimentConfig, PROJECT_ROOT, UCI_URL
from student_risk.data import DataError, download_dataset
from student_risk.experiment import run_experiment


def build_parser():
    parser = argparse.ArgumentParser(description="Обучение и сравнение моделей UCI 697")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, help="CSV или ZIP, по умолчанию data/uci_students.zip")
    source.add_argument(
        "--url", nargs="?", const=UCI_URL, help="Скачать CSV / ZIP по HTTPS; без значения — UCI"
    )
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--linear-epochs", type=int, default=260)
    parser.add_argument("--mlp-epochs", type=int, default=360)
    parser.add_argument("--cv-epochs", type=int, default=180)
    parser.add_argument("--patience", type=int, default=30)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = ExperimentConfig(
            seed=args.seed,
            folds=args.folds,
            linear_epochs=args.linear_epochs,
            mlp_epochs=args.mlp_epochs,
            cv_epochs=args.cv_epochs,
            patience=args.patience,
        )
        config.validate()
        data = args.data or PROJECT_ROOT / "data/uci_students.zip"
        if args.url:
            suffix = ".csv" if args.url.split("?")[0].lower().endswith(".csv") else ".zip"
            data = args.output.resolve() / ("downloaded_source" + suffix)
            download_dataset(data, args.url, progress=lambda message: print(message, flush=True))
        result = run_experiment(
            data, args.output, config, progress=lambda message: print(message, flush=True)
        )
        summary = {
            "run_directory": result["run_directory"],
            "selected_model": result["selected_model"],
            "test": {name: row["test"] for name, row in result["models"].items()},
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except (DataError, ValueError, OSError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Операция прервана пользователем.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
