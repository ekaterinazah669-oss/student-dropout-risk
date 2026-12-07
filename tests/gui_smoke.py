"""Интеграционные сценарии настоящего окна Tkinter; не подменяют ручную UX-оценку."""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from PIL import ImageGrab

from student_risk.config import ExperimentConfig, MODEL_FILES, PROJECT_ROOT
from student_risk.gui import Application
from student_risk.storage import read_latest_run


def capture_window(window, path):
    window.update()
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        # DWM supplies physical coordinates even when Tk uses DPI-virtualized units.
        handle = ctypes.windll.user32.GetAncestor(window.winfo_id(), 2)
        rectangle = wintypes.RECT()
        status = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            handle, 9, ctypes.byref(rectangle), ctypes.sizeof(rectangle)
        )
        if status != 0:
            raise RuntimeError("Не удалось определить границы окна для снимка.")
        bounds = (rectangle.left, rectangle.top, rectangle.right, rectangle.bottom)
    else:
        x, y = window.winfo_rootx(), window.winfo_rooty()
        bounds = (x, y, x + window.winfo_width(), y + window.winfo_height())
    ImageGrab.grab(bbox=bounds).save(path)


def run(screenshots: Path, output: Path, network=False):
    screenshots.mkdir(parents=True, exist_ok=True)
    app = Application()
    app.attributes("-topmost", True)
    app.update()
    checks = []
    errors = []
    callback_errors = []
    app.report_callback_exception = lambda typ, value, trace: callback_errors.append(str(value))
    heartbeat = [0]

    def tick():
        heartbeat[0] += 1
        app.after(10, tick)

    app.after(10, tick)

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append({"scenario": name, "passed": True})
        print("OK:", name, flush=True)

    def wait():
        deadline = time.monotonic() + 120
        while app.jobs.busy:
            app.update()
            time.sleep(0.005)
            if time.monotonic() > deadline:
                raise TimeoutError("Оконная операция не завершилась за 120 секунд.")
        app.update()

    def shot(name):
        app.update()
        time.sleep(0.1)
        capture_window(app, screenshots / name)

    started = time.monotonic()
    with (
        tempfile.TemporaryDirectory() as temporary,
        patch("tkinter.messagebox.showerror", side_effect=lambda *a, **k: errors.append(str(a[1]))),
    ):
        temp = Path(temporary)
        try:
            shot("gui_initial.png")
            check(
                "Окно Tkinter создаётся; есть шесть функциональных вкладок",
                len(app.tabs.tabs()) == 6,
            )
            before_ticks = heartbeat[0]
            app.open_example()
            wait()
            check(
                "Пример загружен из комплекта",
                len(app.session.data.frame) == 4424
                and app.session.saved.model.preprocessor.mode == "onehot",
            )
            check("Цикл Tk продолжает исполняться во время открытия", heartbeat[0] > before_ticks)
            result = app.session.predict_row(1)
            check(
                "Прогноз строки выдаёт три нормированные оценки",
                np.isclose(sum(result["scores"].values()), 1),
            )
            shot("gui_prediction.png")
            app.tabs.select(app.data_tab)
            app.update()
            check("В предпросмотре 100 записей", len(app.preview.tree.get_children()) == 100)
            shot("gui_dataset.png")
            run_dir = read_latest_run(PROJECT_ROOT / "artifacts")
            for candidate in ["numeric_linear", "numeric_mlp", "onehot_linear", "onehot_mlp"]:
                with patch(
                    "tkinter.filedialog.askopenfilename",
                    return_value=str(run_dir / MODEL_FILES[candidate]),
                ):
                    app.load_model()
                    wait()
                check(
                    "Загрузка модели " + candidate,
                    app.session.saved.model.metadata["candidate"] == candidate,
                )
            app.tabs.select(app.prediction_tab)
            app.row_number.set("0")
            before = len(errors)
            app._safe(app.predict_row)
            check("Неверный номер строки даёт обработанное сообщение", len(errors) == before + 1)
            app.row_number.set("1")
            app.predict_row()
            editor = app.open_record_editor()
            app.update()
            actual = editor.calculate()
            expected = app.session.saved.model.predict_proba(app.session.data.frame.iloc[[0]])[0]
            check("Ручной ввод совпадает с прогнозом CSV", np.allclose(actual, expected))
            editor.lift()
            editor.update()
            capture_window(editor, screenshots / "gui_manual_entry.png")
            editor.variables["Course"].set("nan")
            before = len(errors)
            check(
                "NaN в ручной форме отклонён",
                editor.calculate() is None and len(errors) == before + 1,
            )
            editor.restore()
            record_file = temp / "one_record.csv"
            with patch("tkinter.filedialog.asksaveasfilename", return_value=str(record_file)):
                editor.save_record()
            check(
                "Ручная форма сохраняет запись без Target",
                pd.read_csv(record_file, sep=";").shape == (1, 36),
            )
            editor.destroy()
            bad = temp / "bad.csv"
            app.session.data.frame.head(10).drop(columns="Course").to_csv(bad, sep=";", index=False)
            state = app.session.data
            before = len(errors)
            with patch("tkinter.filedialog.askopenfilename", return_value=str(bad)):
                app.load_dataset()
                wait()
            check(
                "Ошибочный CSV не меняет ни путь, ни таблицу",
                app.session.data is state and len(errors) == before + 1,
            )
            bad_model = temp / "bad.npz"
            bad_model.write_bytes(b"corrupt")
            saved = app.session.saved
            before = len(errors)
            with patch("tkinter.filedialog.askopenfilename", return_value=str(bad_model)):
                app.load_model()
                wait()
            check(
                "Повреждённая модель не меняет предыдущий выбор",
                app.session.saved is saved and len(errors) == before + 1,
            )
            with patch("tkinter.filedialog.askopenfilename", return_value=str(record_file)):
                app.load_dataset()
                wait()
            app.predict_row()
            before = len(errors)
            app._safe(app.evaluate_dataset)
            check("CSV без Target прогнозируется; оценка требует Target", len(errors) == before + 1)
            app.open_example()
            wait()
            if network:
                small = app.session.data.frame.groupby("Target").head(15)
                small_file = temp / "small.csv"
                small.to_csv(small_file, sep=";", index=False)
                with patch("tkinter.filedialog.askopenfilename", return_value=str(small_file)):
                    app.load_dataset()
                    wait()
                check(
                    "Для проверки смены источника открыт другой набор",
                    len(app.session.data.frame) == 45,
                )
                old_frame = app.session.data.frame
                downloaded = temp / "downloaded.zip"
                with patch("tkinter.filedialog.asksaveasfilename", return_value=str(downloaded)):
                    app.download_dataset()
                    wait()
                check(
                    "Реальное скачивание заменяет путь и данные вместе",
                    app.session.data.path == downloaded.resolve()
                    and len(app.session.data.frame) == 4424
                    and app.session.data.frame is not old_frame,
                )
            ticks = heartbeat[0]
            old_model = app.session.saved
            cancelled_output = temp / "cancelled_training"
            with patch("tkinter.filedialog.askdirectory", return_value=str(cancelled_output)):
                app.run_training()
            app.after(200, app.cancel_operation)
            wait()
            check(
                "Обучение отменяется без зависания окна",
                heartbeat[0] > ticks + 3 and app.session.saved is old_model,
            )
            check(
                "Отмена не публикует незавершённый эксперимент",
                not (cancelled_output / "latest_run.json").exists(),
            )
            for name in ["linear_epochs", "mlp_epochs", "cv_epochs", "patience"]:
                app.training_values[name].set("2")
            completed_output = temp / "completed_training"
            with patch("tkinter.filedialog.askdirectory", return_value=str(completed_output)):
                app.run_training()
            wait()
            check(
                "Оконный запуск обучения завершается и загружает модель",
                (completed_output / "latest_run.json").is_file()
                and app.session.saved.path.parent.parent == completed_output,
            )
            app.open_example()
            wait()
            app.evaluate_dataset()
            wait()
            check("Оценка всего набора отображает метрики", app.session.last_metrics is not None)
            metric_file = temp / "metrics.json"
            with patch("tkinter.filedialog.asksaveasfilename", return_value=str(metric_file)):
                app.export_metrics()
            check(
                "Метрики экспортируются с явной областью оценки",
                json.loads(metric_file.read_text(encoding="utf-8"))["evaluation_scope"]
                == "loaded_dataset_not_independent_test",
            )
            predicted_file = temp / "predictions.csv"
            with patch("tkinter.filedialog.asksaveasfilename", return_value=str(predicted_file)):
                app.export_dataset()
                wait()
            check(
                "Пакетный экспорт содержит все записи",
                len(pd.read_csv(predicted_file, sep=";")) == 4424,
            )
            app.run_diagnostics()
            wait()
            check(
                "Оконная диагностика считает интервалы и ошибки",
                "confidence_intervals" in app._diagnostics,
            )
            html = temp / "diagnostics.html"
            with patch("tkinter.filedialog.asksaveasfilename", return_value=str(html)):
                app.export_diagnostics()
            check(
                "HTML-отчёт сохраняется из окна",
                "<!doctype html>" in html.read_text(encoding="utf-8"),
            )
            app.tabs.select(app.training_tab)
            for name, value in ExperimentConfig().to_dict().items():
                if name in app.training_values:
                    app.training_values[name].set(str(value))
            app.show_packaged_results()
            shot("gui_training_results.png")
            app.tabs.select(app.model_tab)
            shot("gui_model.png")
            check("Не было необработанных исключений обработчиков Tk", not callback_errors)
            app.reset_session()
            check(
                "Сброс очищает данные, модель и результаты",
                app.session.data is None and app.session.saved is None,
            )
            payload = {
                "test_kind": "real_Tk_window_programmatic_integration",
                "manual_ux_review": False,
                "tcl_patchlevel": str(app.tk.call("info", "patchlevel")),
                "network_download_tested": network,
                "checks": checks,
                "checks_passed": len(checks),
                "expected_error_messages": errors,
                "callback_errors": callback_errors,
                "seconds": round(time.monotonic() - started, 3),
                "screenshots": sorted(path.name for path in screenshots.glob("*.png")),
            }
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print("GUI checks passed:", len(checks), flush=True)
        finally:
            app.attributes("-topmost", False)
            app.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--screenshots", type=Path, default=PROJECT_ROOT / "docs/screenshots")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "docs/gui_test_results.json")
    parser.add_argument(
        "--network", action="store_true", help="Дополнительно выполнить настоящее скачивание UCI"
    )
    options = parser.parse_args()
    run(options.screenshots, options.output, options.network)
