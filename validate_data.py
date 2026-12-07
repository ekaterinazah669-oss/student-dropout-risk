"""Проверка всех ошибок входного файла и сохранение диагностического JSON."""

import argparse
import sys
from pathlib import Path

from student_risk.data import DataError, read_dataset
from student_risk.quality import format_quality, inspect_quality, numeric_overview
from student_risk.storage import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="Проверка структуры и значений CSV / ZIP")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="JSON с проблемами и числовой статистикой")
    args = parser.parse_args(argv)
    try:
        frame = read_dataset(args.data)
        report = inspect_quality(frame)
        report["numeric_overview"] = numeric_overview(frame)
        if args.output:
            write_json(args.output, report)
        print(format_quality(report))
        return 0 if report["valid_for_prediction"] else 2
    except (DataError, OSError, ValueError) as error:
        print(f"Ошибка чтения: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
