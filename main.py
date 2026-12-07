"""
Автор: Захарова Екатерина Теймуразовна
Тема: Разработка интеллектуальной системы прогнозирования риска отчисления
студентов на основе нейронной сети.

Учебный графический прототип. Решение о взаимодействии со студентом принимает
сотрудник университета; вероятность модели является вспомогательным показателем.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tkinter as tk
import urllib.request
import zipfile
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd


CLASS_LABELS = {"Dropout": "Отчислен", "Enrolled": "Продолжает обучение", "Graduate": "Выпускник"}
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip"


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


class SavedModel:
    """Загружает сохраненные параметры и выполняет прямой проход сети."""

    def __init__(self, path: Path) -> None:
        payload = np.load(path, allow_pickle=False)
        self.layer_sizes = payload["layer_sizes"].astype(int).tolist()
        self.mean = payload["mean"]
        self.scale = payload["scale"]
        self.feature_names = payload["feature_names"].astype(str).tolist()
        self.class_names = payload["class_names"].astype(str).tolist()
        self.weights = [payload[f"weight_{index}"] for index in range(len(self.layer_sizes) - 1)]
        self.biases = [payload[f"bias_{index}"] for index in range(len(self.layer_sizes) - 1)]

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        missing = [name for name in self.feature_names if name not in frame.columns]
        if missing:
            raise ValueError("В данных отсутствуют признаки: " + ", ".join(missing[:8]))
        value = (frame[self.feature_names].astype(float).to_numpy() - self.mean) / self.scale
        for layer_id, (weight, bias) in enumerate(zip(self.weights, self.biases, strict=True)):
            value = value @ weight + bias
            value = softmax(value) if layer_id == len(self.weights) - 1 else np.maximum(value, 0.0)
        return value


class Application(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Прогнозирование риска отчисления студентов")
        self.geometry("980x690")
        self.minsize(900, 620)
        self.dataset: pd.DataFrame | None = None
        self.dataset_path: Path | None = None
        self.model: SavedModel | None = None
        self.model_path: Path | None = None
        self._build_interface()

    def _build_interface(self) -> None:
        style = ttk.Style(self)
        style.configure("Title.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("Result.TLabel", font=("Segoe UI", 13, "bold"))

        root = ttk.Frame(self, padding=18)
        root.pack(fill="both", expand=True)
        ttk.Label(root, text="Интеллектуальная оценка риска отчисления", style="Title.TLabel").pack(anchor="w")
        ttk.Label(root, text="Учебный прототип на данных UCI. Итоговое решение принимает сотрудник университета.").pack(anchor="w", pady=(2, 14))

        controls = ttk.LabelFrame(root, text="Файлы и модель", padding=12)
        controls.pack(fill="x")
        ttk.Button(controls, text="Загрузить CSV или ZIP", command=self.load_dataset).grid(row=0, column=0, padx=(0, 8), pady=4, sticky="w")
        ttk.Button(controls, text="Скачать набор UCI", command=self.download_dataset).grid(row=0, column=1, padx=8, pady=4, sticky="w")
        ttk.Button(controls, text="Загрузить модель", command=self.load_model).grid(row=0, column=2, padx=8, pady=4, sticky="w")
        ttk.Button(controls, text="Запустить эксперименты", command=self.run_training).grid(row=0, column=3, padx=8, pady=4, sticky="w")
        self.file_status = ttk.Label(controls, text="Набор данных и модель не выбраны")
        self.file_status.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))
        controls.columnconfigure(3, weight=1)

        row_frame = ttk.LabelFrame(root, text="Оценка выбранной записи", padding=12)
        row_frame.pack(fill="x", pady=12)
        ttk.Label(row_frame, text="Номер строки набора данных").grid(row=0, column=0, sticky="w")
        self.row_number = tk.StringVar(value="1")
        ttk.Entry(row_frame, textvariable=self.row_number, width=12).grid(row=0, column=1, padx=8)
        ttk.Button(row_frame, text="Рассчитать риск", command=self.predict_row).grid(row=0, column=2, padx=8)
        ttk.Button(row_frame, text="Оценить весь набор", command=self.evaluate_dataset).grid(row=0, column=3, padx=8)

        results = ttk.LabelFrame(root, text="Результат", padding=12)
        results.pack(fill="both", expand=True)
        self.result_label = ttk.Label(results, text="Загрузите набор данных и сохраненную модель.", style="Result.TLabel")
        self.result_label.pack(anchor="w")
        self.probability_text = tk.Text(results, height=10, wrap="word", font=("Consolas", 11))
        self.probability_text.pack(fill="both", expand=True, pady=(10, 0))
        self.probability_text.configure(state="disabled")

    def _set_text(self, value: str) -> None:
        self.probability_text.configure(state="normal")
        self.probability_text.delete("1.0", "end")
        self.probability_text.insert("1.0", value)
        self.probability_text.configure(state="disabled")

    def _refresh_status(self) -> None:
        data = self.dataset_path.name if self.dataset_path else "не выбран"
        model = self.model_path.name if self.model_path else "не выбрана"
        self.file_status.configure(text=f"Данные: {data}. Модель: {model}.")

    def load_dataset(self) -> None:
        selected = filedialog.askopenfilename(filetypes=[("Данные", "*.csv *.zip"), ("Все файлы", "*.*")])
        if not selected:
            return
        path = Path(selected)
        try:
            if path.suffix.lower() == ".zip":
                with zipfile.ZipFile(path) as archive:
                    names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
                    if not names:
                        raise ValueError("В архиве нет CSV-файла.")
                    with archive.open(names[0]) as stream:
                        frame = pd.read_csv(stream, sep=";")
            else:
                frame = pd.read_csv(path, sep=";")
            frame.columns = [str(column).strip().replace("\ufeff", "") for column in frame.columns]
            self.dataset = frame
            self.dataset_path = path
            self._refresh_status()
            self._set_text(f"Загружено строк: {len(frame)}\nСтолбцов: {len(frame.columns)}")
        except Exception as error:
            messagebox.showerror("Ошибка загрузки", str(error))

    def download_dataset(self) -> None:
        selected = filedialog.asksaveasfilename(
            title="Сохранить набор UCI",
            defaultextension=".zip",
            initialfile="uci_students.zip",
            filetypes=[("ZIP", "*.zip")],
        )
        if not selected:
            return
        try:
            urllib.request.urlretrieve(UCI_ZIP_URL, selected)
            self.dataset_path = Path(selected)
            self._refresh_status()
            messagebox.showinfo("Загрузка завершена", "Набор UCI сохранен. Нажмите «Загрузить CSV или ZIP» для проверки файла.")
        except Exception as error:
            messagebox.showerror("Ошибка загрузки", str(error))

    def load_model(self) -> None:
        selected = filedialog.askopenfilename(filetypes=[("Модель NumPy", "*.npz"), ("Все файлы", "*.*")])
        if not selected:
            return
        try:
            self.model_path = Path(selected)
            self.model = SavedModel(self.model_path)
            self._refresh_status()
            self._set_text("Модель загружена. Архитектура: " + "-".join(map(str, self.model.layer_sizes)))
        except Exception as error:
            messagebox.showerror("Ошибка модели", str(error))

    def run_training(self) -> None:
        if self.dataset_path is None:
            messagebox.showwarning("Нет данных", "Сначала загрузите исходный ZIP или CSV.")
            return
        output_dir = filedialog.askdirectory(title="Выберите каталог для результатов эксперимента")
        if not output_dir:
            return
        command = [sys.executable, str(Path(__file__).with_name("train_model.py")), "--data", str(self.dataset_path), "--output", output_dir]
        try:
            completed = subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8")
            messagebox.showinfo("Эксперимент завершен", "Модели и метрики сохранены в выбранном каталоге.")
            self._set_text(completed.stdout[-5000:])
        except subprocess.CalledProcessError as error:
            messagebox.showerror("Ошибка эксперимента", error.stderr or str(error))

    def predict_row(self) -> None:
        if self.dataset is None or self.model is None:
            messagebox.showwarning("Недостаточно данных", "Загрузите набор данных и модель.")
            return
        try:
            row_index = int(self.row_number.get()) - 1
            if row_index < 0 or row_index >= len(self.dataset):
                raise ValueError("Номер строки выходит за границы набора данных.")
            probabilities = self.model.predict_proba(self.dataset.iloc[[row_index]])[0]
            predicted_index = int(np.argmax(probabilities))
            predicted_class = self.model.class_names[predicted_index]
            dropout_index = self.model.class_names.index("Dropout")
            dropout_risk = probabilities[dropout_index]
            self.result_label.configure(text=f"Класс: {CLASS_LABELS.get(predicted_class, predicted_class)}. Риск отчисления: {dropout_risk:.1%}")
            lines = [f"{CLASS_LABELS.get(name, name)}: {probability:.2%}" for name, probability in zip(self.model.class_names, probabilities, strict=True)]
            if "Target" in self.dataset.columns:
                lines.append(f"\nФактический класс: {CLASS_LABELS.get(str(self.dataset.iloc[row_index]['Target']), str(self.dataset.iloc[row_index]['Target']))}")
            lines.append("\nРезультат модели используется как сигнал для проверки, а не как автоматическое решение.")
            self._set_text("\n".join(lines))
        except Exception as error:
            messagebox.showerror("Ошибка расчета", str(error))

    def evaluate_dataset(self) -> None:
        if self.dataset is None or self.model is None:
            messagebox.showwarning("Недостаточно данных", "Загрузите набор данных и модель.")
            return
        if "Target" not in self.dataset.columns:
            messagebox.showwarning("Нет Target", "В наборе данных отсутствует целевой столбец Target.")
            return
        probabilities = self.model.predict_proba(self.dataset)
        predictions = np.argmax(probabilities, axis=1)
        mapping = {name: index for index, name in enumerate(self.model.class_names)}
        expected = self.dataset["Target"].astype(str).map(mapping).to_numpy()
        accuracy = float((predictions == expected).mean())
        self.result_label.configure(text=f"Точность на загруженном наборе: {accuracy:.1%}")
        self._set_text(json.dumps({"строк": len(self.dataset), "accuracy": accuracy}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    Application().mainloop()
