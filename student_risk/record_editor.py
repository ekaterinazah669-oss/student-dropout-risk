"""Форма ручного ввода одной записи без обязательной загрузки CSV."""

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import pandas as pd

from .config import CLASS_LABELS, FEATURES, TEMPORAL_NOTE
from .data import DataError, category_labels, russian_dictionary, validate_features
from .widgets import TextPanel


class RecordEditor(tk.Toplevel):
    def __init__(self, parent, model, initial=None):
        super().__init__(parent)
        self.title("Ручной ввод записи")
        self.geometry("980x760")
        self.minsize(800, 600)
        self.model = model
        self.variables = {}
        self.initial = dict(initial) if initial is not None else {}
        self.transient(parent)
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)
        ttk.Label(
            root,
            text="Заполните все 36 признаков. Target для прогноза не требуется.",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", pady=(0, 7))
        area = ttk.Frame(root)
        area.pack(fill="both", expand=True)
        canvas = tk.Canvas(area, highlightthickness=0)
        scroll = ttk.Scrollbar(area, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.form = ttk.Frame(canvas)
        window = canvas.create_window((0, 0), window=self.form, anchor="nw")
        self.form.bind(
            "<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        names = russian_dictionary()
        labels = category_labels()
        for i, name in enumerate(FEATURES):
            row, column = i % 18, (i // 18) * 2
            ttk.Label(self.form, text=names.get(name, name), wraplength=240).grid(
                row=row, column=column, padx=(4, 8), pady=5, sticky="w"
            )
            value = self.initial.get(name, "")
            variable = tk.StringVar(value=str(value))
            self.variables[name] = variable
            if name in labels:
                codes = sorted(labels[name], key=lambda code: float(code))
                entry = ttk.Combobox(self.form, textvariable=variable, values=codes, width=15)
            else:
                entry = ttk.Entry(self.form, textvariable=variable, width=17)
            entry.grid(row=row, column=column + 1, padx=(0, 15), pady=5, sticky="ew")
        self.form.columnconfigure(1, weight=1)
        self.form.columnconfigure(3, weight=1)
        controls = ttk.Frame(root)
        controls.pack(fill="x", pady=8)
        ttk.Button(controls, text="Рассчитать", command=self.calculate).pack(side="left", padx=4)
        ttk.Button(controls, text="Сохранить запись CSV", command=self.save_record).pack(
            side="left", padx=4
        )
        ttk.Button(controls, text="Вернуть исходные значения", command=self.restore).pack(
            side="left", padx=4
        )
        ttk.Button(controls, text="Закрыть", command=self.destroy).pack(side="right", padx=4)
        self.result = TextPanel(root, height=6)
        self.result.pack(fill="x")
        self.result.set(
            "Категории задаются числовыми кодами UCI. Расшифровки доступны в словаре проекта.\n"
            + TEMPORAL_NOTE
        )

    def values(self) -> pd.DataFrame:
        record = {}
        for name, variable in self.variables.items():
            text = variable.get().strip().replace(",", ".")
            if not text:
                raise DataError(f"Не заполнен признак «{name}».")
            try:
                record[name] = float(text)
            except ValueError as error:
                raise DataError(f"Некорректное число в признаке «{name}».") from error
        frame = pd.DataFrame([record], columns=FEATURES)
        validate_features(frame)
        return frame

    def calculate(self):
        try:
            frame = self.values()
            p = self.model.predict_proba(frame)[0]
            selected = self.model.class_names[int(p.argmax())]
            lines = [f"Класс: {CLASS_LABELS[selected]}", "Оценки softmax:"]
            lines.extend(
                f"{CLASS_LABELS[name]}: {score:.2%}"
                for name, score in zip(self.model.class_names, p, strict=True)
            )
            unknown = self.model.preprocessor.unknown_categories(frame)
            if unknown:
                lines.append("Встречены новые коды категорий: используется канал UNKNOWN.")
            lines.extend(["", TEMPORAL_NOTE])
            self.result.set("\n".join(lines))
            return p
        except (DataError, ValueError) as error:
            messagebox.showerror("Ошибка записи", str(error), parent=self)
            return None

    def save_record(self):
        try:
            frame = self.values()
            selected = filedialog.asksaveasfilename(
                parent=self,
                defaultextension=".csv",
                initialfile="student_record.csv",
                filetypes=[("CSV", "*.csv")],
            )
            if selected:
                frame.to_csv(Path(selected), sep=";", index=False, encoding="utf-8-sig")
                self.result.set(
                    "Запись сохранена. Этот CSV можно открыть в основном окне для прогноза."
                )
        except (DataError, OSError) as error:
            messagebox.showerror("Ошибка сохранения", str(error), parent=self)

    def restore(self):
        for name, variable in self.variables.items():
            variable.set(str(self.initial.get(name, "")))
        self.result.set("Исходные значения восстановлены.")
