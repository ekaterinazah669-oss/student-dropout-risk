"""Русскоязычный интерфейс; обращения к виджетам выполняются в потоке Tk."""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .config import CLASS_LABELS, ExperimentConfig, MODEL_FILES, PROJECT_ROOT, TEMPORAL_NOTE
from .data import (
    DataError,
    dataset_digest,
    display_record,
    read_dataset,
    russian_dictionary,
    validate_target,
)
from .experiment import run_experiment
from .jobs import JobRunner
from .metrics import format_metrics
from .session import Session, prepare_dataset, prepare_download, prepare_model
from .storage import export_predictions, write_json
from .widgets import DataPreview, TextPanel


class Application(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Оценка исходов обучения — учебный проект")
        width = min(1180, self.winfo_screenwidth() - 80)
        height = min(860, self.winfo_screenheight() - 90)
        self.geometry(f"{width}x{height}+30+30")
        self.minsize(940, 680)
        self.session = Session()
        self.jobs = JobRunner()
        self._on_success = None
        self._closing = False
        self._poll_id = None
        self._buttons = []
        self._diagnostics = None
        self._diagnostics_revision = None
        self._build_interface()
        self.protocol("WM_DELETE_WINDOW", self.close_application)
        self._poll_id = self.after(50, self._poll_jobs)

    def _button(self, parent, text, command, **grid):
        button = ttk.Button(parent, text=text, command=lambda: self._safe(command))
        button.grid(**grid)
        self._buttons.append(button)
        return button

    def _build_interface(self):
        style = ttk.Style(self)
        style.configure("Title.TLabel", font=("Segoe UI", 17, "bold"))
        style.configure("Result.TLabel", font=("Segoe UI", 12, "bold"))
        style.configure("Treeview", rowheight=23, font=("Segoe UI", 9))
        root = ttk.Frame(self, padding=14)
        root.pack(fill="both", expand=True)
        ttk.Label(root, text="Интеллектуальная оценка исходов обучения", style="Title.TLabel").pack(
            anchor="w"
        )
        ttk.Label(
            root,
            text="Учебный прототип на UCI 697. Итоговое решение принимает сотрудник университета.",
        ).pack(anchor="w", pady=(2, 8))
        files = ttk.LabelFrame(root, text="Данные и сохранённая модель", padding=8)
        files.pack(fill="x")
        self._button(
            files, "Открыть пример из комплекта", self.open_example, row=0, column=0, padx=4, pady=3
        )
        self._button(
            files, "Загрузить CSV / ZIP", self.load_dataset, row=0, column=1, padx=4, pady=3
        )
        self._button(
            files, "Скачать и открыть UCI", self.download_dataset, row=0, column=2, padx=4, pady=3
        )
        self._button(
            files, "Загрузить модель NPZ", self.load_model, row=0, column=3, padx=4, pady=3
        )
        self.data_status = ttk.Label(files, text="Данные: не выбраны", wraplength=1040)
        self.data_status.grid(row=1, column=0, columnspan=4, sticky="w", padx=4)
        self.model_status = ttk.Label(files, text="Модель: не выбрана", wraplength=1040)
        self.model_status.grid(row=2, column=0, columnspan=4, sticky="w", padx=4)
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, pady=9)
        self.prediction_tab = ttk.Frame(self.tabs, padding=10)
        self.data_tab = ttk.Frame(self.tabs, padding=8)
        self.profile_tab = ttk.Frame(self.tabs, padding=8)
        self.model_tab = ttk.Frame(self.tabs, padding=8)
        self.training_tab = ttk.Frame(self.tabs, padding=10)
        self.diagnostics_tab = ttk.Frame(self.tabs, padding=10)
        for page, title in (
            (self.prediction_tab, "Прогноз и оценка"),
            (self.data_tab, "Таблица данных"),
            (self.profile_tab, "Статистика"),
            (self.model_tab, "Модель"),
            (self.training_tab, "Обучение"),
            (self.diagnostics_tab, "Диагностика"),
        ):
            self.tabs.add(page, text=title)
        self._build_prediction()
        self._build_data()
        self._build_training()
        self._build_diagnostics()
        self.profile_text = TextPanel(self.profile_tab)
        self.profile_text.pack(fill="both", expand=True)
        self.model_text = TextPanel(self.model_tab)
        self.model_text.pack(fill="both", expand=True)
        ttk.Label(root, text=TEMPORAL_NOTE, wraplength=1080, foreground="#555555").pack(fill="x")
        footer = ttk.Frame(root)
        footer.pack(fill="x", pady=(7, 0))
        self.status = tk.StringVar(value="Готово. Откройте пример или выберите свои файлы.")
        ttk.Label(footer, textvariable=self.status, wraplength=820).pack(
            side="left", fill="x", expand=True
        )
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=100)
        self.progress.pack(side="left", padx=8)
        self.cancel_button = ttk.Button(
            footer, text="Отменить", command=self.cancel_operation, state="disabled"
        )
        self.cancel_button.pack(side="left")
        self._build_menu()

    def _build_menu(self):
        menu = tk.Menu(self)
        file_menu = tk.Menu(menu, tearoff=False)
        for label, action in [
            ("Открыть пример", self.open_example),
            ("Загрузить данные", self.load_dataset),
            ("Скачать UCI", self.download_dataset),
            ("Загрузить модель", self.load_model),
            ("Сбросить выбор", self.reset_session),
        ]:
            file_menu.add_command(label=label, command=lambda callback=action: self._safe(callback))
        file_menu.add_separator()
        file_menu.add_command(label="Выход", command=self.close_application)
        menu.add_cascade(label="Файл", menu=file_menu)
        analysis_menu = tk.Menu(menu, tearoff=False)
        analysis_menu.add_command(
            label="Диагностика прогнозов", command=lambda: self._safe(self.run_diagnostics)
        )
        analysis_menu.add_command(
            label="Важность признаков на валидации", command=lambda: self._safe(self.run_importance)
        )
        menu.add_cascade(label="Анализ", menu=analysis_menu)
        menu.add_command(label="Справка", command=self.show_help)
        self.configure(menu=menu)

    def _build_prediction(self):
        controls = ttk.Frame(self.prediction_tab)
        controls.pack(fill="x")
        ttk.Label(controls, text="Строка (от 1)").grid(row=0, column=0)
        self.row_number = tk.StringVar(value="1")
        self.row_input = ttk.Spinbox(controls, from_=1, to=1, width=9, textvariable=self.row_number)
        self.row_input.grid(row=0, column=1, padx=6)
        self._button(controls, "Рассчитать строку", self.predict_row, row=0, column=2, padx=4)
        self._button(controls, "Оценить весь набор", self.evaluate_dataset, row=0, column=3, padx=4)
        self._button(
            controls, "Экспорт прогнозов CSV", self.export_dataset, row=0, column=4, padx=4
        )
        self._button(
            controls, "Сохранить метрики JSON", self.export_metrics, row=1, column=2, pady=6
        )
        self._button(controls, "Сбросить выбор", self.reset_session, row=1, column=3, pady=6)
        self._button(controls, "Справка", self.show_help, row=1, column=4, pady=6)
        self._button(
            controls,
            "Ручной ввод записи",
            self.open_record_editor,
            row=1,
            column=0,
            columnspan=2,
            pady=6,
        )
        self.result_label = ttk.Label(
            self.prediction_tab,
            text="Загрузите набор и модель.",
            style="Result.TLabel",
            wraplength=1020,
        )
        self.result_label.pack(anchor="w", pady=8)
        self.result_text = TextPanel(self.prediction_tab)
        self.result_text.pack(fill="both", expand=True)
        self.result_text.set(
            "Target обязателен для оценки качества и обучения. Для прогноза достаточно 36 входных признаков."
        )

    def _build_data(self):
        ttk.Label(
            self.data_tab,
            text="Показаны первые 100 строк. Выбор записи изменяет номер на вкладке прогноза.",
        ).pack(anchor="w", pady=(0, 5))
        self.preview = DataPreview(self.data_tab)
        self.preview.pack(fill="both", expand=True)
        self.preview.tree.bind("<<TreeviewSelect>>", self.select_preview_row)

    def _build_training(self):
        ttk.Label(
            self.training_tab,
            text="Сравниваются numeric / one-hot и линейная модель / сеть 64–32.\n"
            "CV использует только обучающую и валидационную части; тест исключён из выбора модели.",
            wraplength=1000,
        ).pack(anchor="w", pady=(0, 8))
        config_frame = ttk.Frame(self.training_tab)
        config_frame.pack(fill="x")
        self.training_values = {}
        settings = [
            ("seed", "Seed", 42),
            ("folds", "Блоки CV", 3),
            ("linear_epochs", "Эпохи linear", 260),
            ("mlp_epochs", "Эпохи MLP", 360),
            ("cv_epochs", "Эпохи CV", 180),
            ("patience", "Patience", 30),
        ]
        for i, (name, title, value) in enumerate(settings):
            ttk.Label(config_frame, text=title).grid(row=0, column=i, padx=5, sticky="w")
            variable = tk.StringVar(value=str(value))
            self.training_values[name] = variable
            ttk.Entry(config_frame, textvariable=variable, width=12).grid(
                row=1, column=i, padx=5, pady=4
            )
        controls = ttk.Frame(self.training_tab)
        controls.pack(fill="x", pady=8)
        self._button(controls, "Запустить эксперимент", self.run_training, row=0, column=0, padx=4)
        self._button(
            controls,
            "Показать результаты из комплекта",
            self.show_packaged_results,
            row=0,
            column=1,
            padx=4,
        )
        self.training_log = TextPanel(self.training_tab)
        self.training_log.pack(fill="both", expand=True)
        self.training_log.set(
            "Результаты каждого успешного запуска сохраняются в отдельный каталог.\n"
            "Отмена не заменяет завершённый эксперимент. Параметры фиксируются в JSON."
        )

    def _safe(self, action):
        try:
            if self.jobs.busy:
                raise DataError("Дождитесь завершения операции или нажмите «Отменить».")
            action()
        except Exception as error:
            self.show_error(str(error))

    def show_error(self, message):
        self.status.set("Ошибка. Выбранные ранее данные и модель сохранены.")
        messagebox.showerror("Ошибка", message, parent=self)

    def _start_job(self, name, operation, on_success):
        self.jobs.start(name, operation)
        self._on_success = on_success
        for button in self._buttons:
            button.configure(state="disabled")
        self.row_input.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.progress.start(12)
        self.status.set(name)

    def _finish_job(self):
        self.progress.stop()
        self.cancel_button.configure(state="disabled")
        for button in self._buttons:
            button.configure(state="normal")
        self.row_input.configure(state="normal")

    def _poll_jobs(self):
        for event in self.jobs.poll():
            if event.kind == "progress":
                self.status.set(event.payload)
                if self.jobs.name == "Обучение моделей":
                    self.training_log.append(event.payload)
                continue
            self._finish_job()
            if self._closing:
                self.destroy()
                return
            if event.kind == "completed":
                callback = self._on_success
                self._on_success = None
                self.status.set("Операция завершена.")
                self._safe(lambda: callback(event.payload))
            elif event.kind == "failed":
                self.show_error(event.payload)
            elif event.kind == "cancelled":
                self.status.set(event.payload)
        if self.winfo_exists():
            self._poll_id = self.after(50, self._poll_jobs)

    def _refresh_data(self):
        data = self.session.data
        if data:
            self.data_status.configure(
                text=f"Данные: {data.path.name} — {len(data.frame)} строк, {len(data.frame.columns)} столбцов"
            )
            self.row_input.configure(to=len(data.frame))
            self.row_number.set("1")
            self.preview.set(data.frame, russian_dictionary())
            profile = data.profile
            lines = [
                f"Файл: {data.path}",
                f"Строк: {profile['rows']}",
                f"Входных признаков: {profile['features']}",
                f"Пропусков во всей таблице: {profile['missing_cells']}",
                f"Полных дубликатов строк: {profile['duplicate_rows']}",
                f"SHA256: {profile['sha256']}",
            ]
            if "classes" in profile:
                lines.append("\nЧисло записей каждого исхода:")
                lines.extend(
                    f"{CLASS_LABELS[name]}: {count}" for name, count in profile["classes"].items()
                )
            else:
                lines.append(
                    "\nTarget отсутствует: доступны прогноз и экспорт, оценка качества недоступна."
                )
            lines.append("\nПропуски не заполняются автоматически: ошибочный файл отклоняется.")
            self.profile_text.set("\n".join(lines))
        else:
            self.data_status.configure(text="Данные: не выбраны")
            self.preview.clear()
            self.profile_text.set("")

    def _refresh_model(self):
        saved = self.session.saved
        if saved:
            model = saved.model
            self.model_status.configure(
                text=f"Модель: {saved.path.name} — {'–'.join(map(str, model.layer_sizes))}, {model.preprocessor.mode}"
            )
            self.model_text.set(
                json.dumps(self.session.model_summary(), ensure_ascii=False, indent=2)
            )
        else:
            self.model_status.configure(text="Модель: не выбрана")
            self.model_text.set("")

    def _accept_data(self, state):
        self.session.set_dataset(state)
        self._refresh_data()
        self.result_label.configure(text="Набор загружен. Укажите строку или оцените весь набор.")
        self.result_text.set(
            f"Проверена таблица из {len(state.frame)} строк.\nПуть и данные в памяти согласованы."
        )
        self._diagnostics = None

    def open_example(self):
        def work(cancel, progress):
            data = prepare_dataset(PROJECT_ROOT / "data/uci_students.zip", cancel)
            model = prepare_model(Session.packaged_model(PROJECT_ROOT), cancel)
            return data, model

        def accept(result):
            self._accept_data(result[0])
            self.session.set_model(result[1])
            self._refresh_model()
            self.predict_row()

        self._start_job("Открытие примера", work, accept)

    def load_dataset(self):
        selected = filedialog.askopenfilename(
            parent=self, filetypes=[("Данные CSV / ZIP", "*.csv *.zip")]
        )
        if selected:
            self._start_job(
                "Проверка данных",
                lambda cancel, progress: prepare_dataset(selected, cancel),
                self._accept_data,
            )

    def download_dataset(self):
        selected = filedialog.asksaveasfilename(
            parent=self,
            title="Скачать и открыть UCI",
            defaultextension=".zip",
            initialfile="uci_students.zip",
            filetypes=[("ZIP", "*.zip")],
        )
        if selected:
            self._start_job(
                "Скачивание UCI",
                lambda cancel, progress: prepare_download(selected, cancel, progress),
                self._accept_data,
            )

    def load_model(self):
        selected = filedialog.askopenfilename(parent=self, filetypes=[("Модель NumPy", "*.npz")])
        if not selected:
            return

        def accept(state):
            self.session.set_model(state)
            self._refresh_model()
            self.result_label.configure(text="Модель загружена. Выполните новый расчёт.")
            self.result_text.set(TEMPORAL_NOTE)

        self._start_job(
            "Проверка модели", lambda cancel, progress: prepare_model(selected, cancel), accept
        )

    def select_preview_row(self, event=None):
        selection = self.preview.tree.selection()
        if selection and not self.jobs.busy:
            self.row_number.set(selection[0])

    def predict_row(self):
        result = self.session.predict_row(self.row_number.get())
        dropout = result["scores"]["Dropout"]
        self.result_label.configure(text=f"Класс: {result['label']}. Оценка Dropout: {dropout:.1%}")
        lines = [f"Строка: {result['row_number']}", "", "Оценки классов (softmax):"]
        lines.extend(
            f"{CLASS_LABELS[name]}: {score:.2%}" for name, score in result["scores"].items()
        )
        if "actual_class" in result:
            lines.append(f"\nФактический исход UCI: {CLASS_LABELS[result['actual_class']]}")
        unknown = self.session.saved.model.preprocessor.unknown_categories(
            self.session.data.frame.iloc[[result["row_number"] - 1]]
        )
        if unknown:
            lines.append(
                "\nЕсть категории, не встречавшиеся при обучении: используется канал UNKNOWN."
            )
        lines.extend(["", TEMPORAL_NOTE, "", "Поля выбранной записи:"])
        record = self.session.data.frame.iloc[result["row_number"] - 1]
        lines.extend(f"{name}: {value}" for name, value in display_record(record))
        self.result_text.set("\n".join(lines))

    def evaluate_dataset(self):
        data, saved = self.session.require_ready()
        validate_target(data.frame)
        revision = self.session.revision

        def accept(result):
            probabilities, metrics = result
            self.session.accept_evaluation(probabilities, metrics, revision)
            self.result_label.configure(
                text=f"Accuracy на загруженной таблице: {metrics['accuracy']:.1%}"
            )
            self.result_text.set(
                format_metrics(metrics) + "\n\nТаблица может включать обучающие записи.\n"
                "Это не замена финальному тесту: его метрики сохранены в результатах эксперимента."
            )

        self._start_job(
            "Оценка загруженного набора",
            lambda cancel, progress: self.session.evaluate(cancel, progress),
            accept,
        )

    def export_dataset(self):
        data, saved = self.session.require_ready()
        selected = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".csv",
            initialfile="predictions.csv",
            filetypes=[("CSV", "*.csv")],
        )
        if not selected:
            return

        def work(cancel, progress):
            probabilities = saved.model.predict_proba(data.frame, cancel, progress)
            export_predictions(selected, data.frame, probabilities)
            return selected

        self._start_job(
            "Экспорт прогнозов", work, lambda path: self.status.set(f"Сохранено: {path}")
        )

    def export_metrics(self):
        if self.session.last_metrics is None:
            raise DataError("Сначала выполните оценку всего набора.")
        selected = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".json",
            initialfile="loaded_dataset_metrics.json",
            filetypes=[("JSON", "*.json")],
        )
        if selected:
            payload = {
                "evaluation_scope": "loaded_dataset_not_independent_test",
                "session": self.session.status(),
                "metrics": self.session.last_metrics,
                "temporal_note": TEMPORAL_NOTE,
            }
            write_json(Path(selected), payload)
            self.status.set(f"Метрики сохранены: {selected}")

    def run_training(self):
        if self.session.data is None:
            raise DataError("Сначала загрузите набор с Target.")
        validate_target(self.session.data.frame)
        try:
            settings = {
                name: int(variable.get()) for name, variable in self.training_values.items()
            }
        except ValueError as error:
            raise DataError("Настройки эксперимента должны быть целыми числами.") from error
        config = ExperimentConfig(**settings)
        config.validate()
        output = filedialog.askdirectory(parent=self, title="Папка для результатов экспериментов")
        if not output:
            return
        data = self.session.data
        self.tabs.select(self.training_tab)
        self.training_log.set(
            "Начинается обучение. Окно остаётся доступным; можно отменить операцию."
        )

        def work(cancel, progress):
            if dataset_digest(read_dataset(data.path)) != data.profile["sha256"]:
                raise DataError("Исходный файл изменился. Заново загрузите его перед обучением.")
            result = run_experiment(data.path, output, config, cancel, progress)
            model = prepare_model(
                Path(output) / result["run_directory"] / MODEL_FILES[result["selected_model"]],
                cancel,
            )
            return result, model

        def accept(payload):
            result, model = payload
            self.session.set_model(model)
            self._refresh_model()
            self.training_log.append(
                "\nМодель выбрана по CV до оценки на тесте: " + result["selected_model"]
            )
            self.training_log.append(
                "Новый каталог: " + str(Path(output) / result["run_directory"])
            )
            self.training_log.append(
                json.dumps(
                    {name: row["test"] for name, row in result["models"].items()},
                    ensure_ascii=False,
                    indent=2,
                )
            )

        self._start_job("Обучение моделей", work, accept)

    def show_packaged_results(self):
        from .storage import read_latest_run

        run = read_latest_run(PROJECT_ROOT / "artifacts")
        results = json.loads((run / "experiment_results.json").read_text(encoding="utf-8"))
        summary = {
            "selected_model": results["selected_model"],
            "splits": results["splits"],
            "protocol": results["protocol"],
            "test": {name: value["test"] for name, value in results["models"].items()},
        }
        self.training_log.set(json.dumps(summary, ensure_ascii=False, indent=2))

    def reset_session(self):
        self.session.reset()
        self._refresh_data()
        self._refresh_model()
        self.result_label.configure(text="Выбор сброшен.")
        self.result_text.set("Откройте пример или выберите данные и модель.")
        self._diagnostics = None

    def open_record_editor(self):
        from .record_editor import RecordEditor

        if self.session.saved is None:
            raise DataError("Для ручного ввода сначала загрузите модель.")
        initial = None
        if self.session.data is not None:
            try:
                number = int(self.row_number.get())
            except ValueError as error:
                raise DataError("Номер исходной записи должен быть целым числом.") from error
            if not 1 <= number <= len(self.session.data.frame):
                raise DataError("Номер исходной записи выходит за границы таблицы.")
            initial = self.session.data.frame.iloc[number - 1]
        return RecordEditor(self, self.session.saved.model, initial)

    def _build_diagnostics(self):
        controls = ttk.Frame(self.diagnostics_tab)
        controls.pack(fill="x", pady=(0, 7))
        self._button(controls, "Анализ прогнозов", self.run_diagnostics, row=0, column=0, padx=4)
        self._button(
            controls, "Важность на валидации", self.run_importance, row=0, column=1, padx=4
        )
        self._button(
            controls, "Проверить другой CSV / ZIP", self.inspect_file, row=0, column=2, padx=4
        )
        self._button(
            controls, "Сохранить HTML-отчёт", self.export_diagnostics, row=0, column=3, padx=4
        )
        self.diagnostics_text = TextPanel(self.diagnostics_tab)
        self.diagnostics_text.pack(fill="both", expand=True)
        self.diagnostics_text.set(
            "Анализ включает ошибки, пороги Dropout, группы и условные bootstrap-интервалы.\n"
            "Перестановочная важность рассчитывается только на валидационной части исходного набора.\n"
            "Эти инструменты не превращают оценки в подтверждённый прогноз для другого университета."
        )

    def run_diagnostics(self):
        from .analysis import diagnose_predictions

        data, saved = self.session.require_ready()
        validate_target(data.frame)
        revision = self.session.revision

        def work(cancel, progress):
            p = saved.model.predict_proba(data.frame, cancel, progress)
            return diagnose_predictions(data.frame, p, cancel, progress)

        def accept(result):
            self._diagnostics = result
            self._diagnostics_revision = revision
            self.diagnostics_text.set(json.dumps(result, ensure_ascii=False, indent=2))

        self.tabs.select(self.diagnostics_tab)
        self._start_job("Диагностика прогнозов", work, accept)

    def run_importance(self):
        from .analysis import permutation_importance

        data, saved = self.session.require_ready()
        metadata = saved.model.metadata
        if metadata.get("dataset_sha256") != data.profile["sha256"]:
            raise DataError("Важность требует исходного набора, на котором обучалась эта модель.")
        indices = metadata.get("validation_indices")
        if not indices:
            raise DataError(
                "В модели нет индексов валидационной части. Повторите обучение текущей версией."
            )
        validation = data.frame.iloc[indices].copy()
        self.tabs.select(self.diagnostics_tab)
        self._start_job(
            "Перестановочная важность",
            lambda cancel, progress: permutation_importance(
                saved.model, validation, cancel=cancel, progress=progress
            ),
            lambda result: self.diagnostics_text.set(
                json.dumps(result, ensure_ascii=False, indent=2)
            ),
        )

    def inspect_file(self):
        from .quality import format_quality, inspect_quality, numeric_overview

        selected = filedialog.askopenfilename(parent=self, filetypes=[("CSV / ZIP", "*.csv *.zip")])
        if not selected:
            return

        def work(cancel, progress):
            frame = read_dataset(selected)
            report = inspect_quality(frame)
            report["numeric_overview"] = numeric_overview(frame)
            return report

        def accept(result):
            self.diagnostics_text.set(format_quality(result))
            self.tabs.select(self.diagnostics_tab)

        self._start_job("Диагностика файла", work, accept)

    def export_diagnostics(self):
        from .reporting import export_analysis_html

        data, saved = self.session.require_ready()
        if self._diagnostics is None or self._diagnostics_revision != self.session.revision:
            raise DataError("Сначала выполните «Анализ прогнозов» для текущих данных и модели.")
        selected = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".html",
            initialfile="model_analysis.html",
            filetypes=[("HTML", "*.html")],
        )
        if selected:
            export_analysis_html(
                selected, data.frame, self.session.model_summary(), self._diagnostics
            )
            self.status.set(f"Автономный HTML-отчёт сохранён: {selected}")

    def cancel_operation(self):
        self.jobs.cancel()
        self.cancel_button.configure(state="disabled")
        self.status.set("Запрошена отмена. Ожидание безопасной остановки операции…")

    def close_application(self):
        if self.jobs.busy:
            if not messagebox.askyesno(
                "Завершить работу",
                "Отменить текущую операцию и закрыть окно после её остановки?",
                parent=self,
            ):
                return
            self._closing = True
            self.cancel_operation()
        else:
            self.destroy()

    def show_help(self):
        window = tk.Toplevel(self)
        window.title("Как пользоваться программой")
        window.geometry("740x530")
        panel = TextPanel(window)
        panel.pack(fill="both", expand=True, padx=12, pady=12)
        panel.set(
            "Автор: Захарова Екатерина Теймуразовна.\n\n"
            "1. «Открыть пример» загружает UCI и сеть onehot_mlp из комплекта.\n"
            "2. Для своих записей используйте CSV UTF-8 с теми же 36 именами признаков.\n"
            "3. Для прогноза Target не нужен. Для обучения и оценки Target обязателен.\n"
            "4. Выберите строку, выполните расчёт; весь набор можно экспортировать в CSV.\n"
            "5. На вкладке обучения задайте параметры и папку. Каждый запуск получает свой каталог.\n"
            "6. Кнопка отмены не блокирует окно и не подменяет завершённые результаты.\n\n"
            "Ошибочные файлы отклоняются; предыдущий выбор сохраняется.\n"
            "Неизвестный числовой код категории направляется в канал UNKNOWN.\n\n" + TEMPORAL_NOTE
        )


def launch():
    try:
        app = Application()
        app.mainloop()
    except tk.TclError as error:
        raise SystemExit(
            "Не удалось запустить Tkinter. Установите полный Python с компонентом Tcl/Tk.\n"
            "Проверка установки: python -m tkinter\n" + str(error)
        ) from error
