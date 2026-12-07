"""
Автор: Захарова Екатерина Теймуразовна
Тема: Разработка интеллектуальной системы прогнозирования риска отчисления
студентов на основе нейронной сети.

Скрипт выполняет воспроизводимый эксперимент на исходном ZIP UCI. Модели
реализованы на NumPy, поэтому эксперимент не зависит от внешних ML-фреймворков.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RANDOM_SEED = 42
CLASS_NAMES = np.array(["Dropout", "Enrolled", "Graduate"])
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip"


def load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    """Загружает исходный CSV или ZIP и проверяет целевой столбец."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError("В ZIP не найден CSV-файл.")
            with archive.open(csv_names[0]) as stream:
                frame = pd.read_csv(stream, sep=";")
    else:
        frame = pd.read_csv(path, sep=";")

    frame.columns = [str(column).strip().replace("\ufeff", "") for column in frame.columns]
    if "Target" not in frame.columns:
        raise ValueError("В наборе данных отсутствует столбец Target.")
    features = [column for column in frame.columns if column != "Target"]
    x = frame[features].astype(float).to_numpy()
    mapping = {name: index for index, name in enumerate(CLASS_NAMES)}
    unknown = sorted(set(frame["Target"].astype(str)) - set(mapping))
    if unknown:
        raise ValueError(f"Неизвестные классы в Target: {unknown}")
    y = frame["Target"].astype(str).map(mapping).to_numpy(dtype=int)
    return x, y, features, frame


def stratified_split(y: np.ndarray, ratios: tuple[float, float, float], seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Формирует стратифицированные обучающую, валидационную и тестовую выборки."""
    rng = np.random.default_rng(seed)
    parts = [[], [], []]
    for class_id in np.unique(y):
        indices = np.flatnonzero(y == class_id)
        rng.shuffle(indices)
        n_train = int(round(len(indices) * ratios[0]))
        n_valid = int(round(len(indices) * ratios[1]))
        parts[0].extend(indices[:n_train])
        parts[1].extend(indices[n_train:n_train + n_valid])
        parts[2].extend(indices[n_train + n_valid:])
    result = []
    for values in parts:
        array = np.array(values, dtype=int)
        rng.shuffle(array)
        result.append(array)
    return result[0], result[1], result[2]


def stratified_folds(y: np.ndarray, folds: int, seed: int) -> list[np.ndarray]:
    """Возвращает индексы стратифицированных блоков для кросс-валидации."""
    rng = np.random.default_rng(seed)
    result = [[] for _ in range(folds)]
    for class_id in np.unique(y):
        indices = np.flatnonzero(y == class_id)
        rng.shuffle(indices)
        for fold_id, block in enumerate(np.array_split(indices, folds)):
            result[fold_id].extend(block.tolist())
    return [np.array(sorted(values), dtype=int) for values in result]


def fit_scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return mean, scale


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_count: int = 3) -> np.ndarray:
    matrix = np.zeros((class_count, class_count), dtype=int)
    for expected, predicted in zip(y_true, y_pred, strict=True):
        matrix[int(expected), int(predicted)] += 1
    return matrix


def calculate_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = probabilities.argmax(axis=1)
    matrix = confusion_matrix(y_true, predictions, probabilities.shape[1])
    per_class = {}
    f1_values = []
    for class_id, class_name in enumerate(CLASS_NAMES):
        tp = matrix[class_id, class_id]
        fp = matrix[:, class_id].sum() - tp
        fn = matrix[class_id, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_class[class_name] = {"precision": precision, "recall": recall, "f1": f1, "support": int(matrix[class_id].sum())}
    epsilon = 1e-12
    selected = np.clip(probabilities[np.arange(len(y_true)), y_true], epsilon, 1.0)
    return {
        "accuracy": float((predictions == y_true).mean()),
        "macro_f1": float(np.mean(f1_values)),
        "dropout_recall": float(per_class["Dropout"]["recall"]),
        "log_loss": float(-np.log(selected).mean()),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
    }


@dataclass
class NeuralNetwork:
    """Полносвязная нейронная сеть с ReLU и оптимизатором Adam."""

    layer_sizes: list[int]
    seed: int = RANDOM_SEED
    learning_rate: float = 0.001
    l2: float = 0.0001

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.weights = []
        self.biases = []
        for input_size, output_size in zip(self.layer_sizes[:-1], self.layer_sizes[1:], strict=True):
            limit = np.sqrt(2.0 / input_size)
            self.weights.append(rng.normal(0.0, limit, size=(input_size, output_size)))
            self.biases.append(np.zeros((1, output_size)))
        self.history: dict[str, list[float]] = {"train_loss": [], "validation_loss": []}

    def _forward(self, x: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        activations = [x]
        preactivations = []
        value = x
        for layer_id, (weight, bias) in enumerate(zip(self.weights, self.biases, strict=True)):
            z = value @ weight + bias
            preactivations.append(z)
            value = softmax(z) if layer_id == len(self.weights) - 1 else np.maximum(z, 0.0)
            activations.append(value)
        return activations, preactivations

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self._forward(x)[0][-1]

    def _loss(self, x: np.ndarray, y: np.ndarray) -> float:
        probabilities = self.predict_proba(x)
        selected = np.clip(probabilities[np.arange(len(y)), y], 1e-12, 1.0)
        penalty = 0.5 * self.l2 * sum(float(np.sum(weight * weight)) for weight in self.weights)
        return float(-np.log(selected).mean() + penalty)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_valid: np.ndarray,
        y_valid: np.ndarray,
        epochs: int,
        batch_size: int = 128,
        patience: int = 30,
    ) -> None:
        rng = np.random.default_rng(self.seed)
        moment_w = [np.zeros_like(weight) for weight in self.weights]
        velocity_w = [np.zeros_like(weight) for weight in self.weights]
        moment_b = [np.zeros_like(bias) for bias in self.biases]
        velocity_b = [np.zeros_like(bias) for bias in self.biases]
        beta1, beta2 = 0.9, 0.999
        step = 0
        best_loss = float("inf")
        best_parameters = None
        remaining_patience = patience

        for _ in range(epochs):
            order = rng.permutation(len(x_train))
            for start in range(0, len(order), batch_size):
                step += 1
                batch = order[start:start + batch_size]
                x_batch, y_batch = x_train[batch], y_train[batch]
                activations, preactivations = self._forward(x_batch)
                gradient = activations[-1].copy()
                gradient[np.arange(len(y_batch)), y_batch] -= 1.0
                gradient /= len(y_batch)

                gradients_w = [np.empty_like(weight) for weight in self.weights]
                gradients_b = [np.empty_like(bias) for bias in self.biases]
                for layer_id in reversed(range(len(self.weights))):
                    gradients_w[layer_id] = activations[layer_id].T @ gradient + self.l2 * self.weights[layer_id]
                    gradients_b[layer_id] = gradient.sum(axis=0, keepdims=True)
                    if layer_id:
                        gradient = (gradient @ self.weights[layer_id].T) * (preactivations[layer_id - 1] > 0.0)

                for layer_id in range(len(self.weights)):
                    moment_w[layer_id] = beta1 * moment_w[layer_id] + (1.0 - beta1) * gradients_w[layer_id]
                    velocity_w[layer_id] = beta2 * velocity_w[layer_id] + (1.0 - beta2) * gradients_w[layer_id] ** 2
                    moment_b[layer_id] = beta1 * moment_b[layer_id] + (1.0 - beta1) * gradients_b[layer_id]
                    velocity_b[layer_id] = beta2 * velocity_b[layer_id] + (1.0 - beta2) * gradients_b[layer_id] ** 2
                    corrected_mw = moment_w[layer_id] / (1.0 - beta1**step)
                    corrected_vw = velocity_w[layer_id] / (1.0 - beta2**step)
                    corrected_mb = moment_b[layer_id] / (1.0 - beta1**step)
                    corrected_vb = velocity_b[layer_id] / (1.0 - beta2**step)
                    self.weights[layer_id] -= self.learning_rate * corrected_mw / (np.sqrt(corrected_vw) + 1e-8)
                    self.biases[layer_id] -= self.learning_rate * corrected_mb / (np.sqrt(corrected_vb) + 1e-8)

            train_loss = self._loss(x_train, y_train)
            validation_loss = self._loss(x_valid, y_valid)
            self.history["train_loss"].append(train_loss)
            self.history["validation_loss"].append(validation_loss)
            if validation_loss < best_loss - 1e-5:
                best_loss = validation_loss
                best_parameters = ([weight.copy() for weight in self.weights], [bias.copy() for bias in self.biases])
                remaining_patience = patience
            else:
                remaining_patience -= 1
                if remaining_patience <= 0:
                    break
        if best_parameters is not None:
            self.weights, self.biases = best_parameters

    def save(self, path: Path, mean: np.ndarray, scale: np.ndarray, feature_names: list[str]) -> None:
        payload = {
            "layer_sizes": np.array(self.layer_sizes, dtype=int),
            "mean": mean,
            "scale": scale,
            "feature_names": np.array(feature_names, dtype=str),
            "class_names": CLASS_NAMES.astype(str),
        }
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases, strict=True)):
            payload[f"weight_{index}"] = weight
            payload[f"bias_{index}"] = bias
        np.savez_compressed(path, **payload)


def train_one_model(
    layer_sizes: list[int],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    epochs: int,
    seed: int,
) -> NeuralNetwork:
    model = NeuralNetwork(layer_sizes=layer_sizes, seed=seed)
    model.fit(x_train, y_train, x_valid, y_valid, epochs=epochs)
    return model


def cross_validate(x: np.ndarray, y: np.ndarray, layer_sizes: list[int], epochs: int, seed: int) -> dict:
    folds = stratified_folds(y, folds=3, seed=seed)
    scores = []
    all_indices = np.arange(len(y))
    for fold_id, test_indices in enumerate(folds):
        train_indices = np.setdiff1d(all_indices, test_indices, assume_unique=True)
        train_sub, valid_sub, _ = stratified_split(y[train_indices], (0.85, 0.15, 0.0), seed + fold_id)
        actual_train = train_indices[train_sub]
        actual_valid = train_indices[valid_sub]
        mean, scale = fit_scaler(x[actual_train])
        train_x = (x[actual_train] - mean) / scale
        valid_x = (x[actual_valid] - mean) / scale
        test_x = (x[test_indices] - mean) / scale
        model = train_one_model(layer_sizes, train_x, y[actual_train], valid_x, y[actual_valid], epochs, seed + fold_id)
        metrics = calculate_metrics(y[test_indices], model.predict_proba(test_x))
        scores.append({"fold": fold_id + 1, "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]})
    return {
        "folds": scores,
        "accuracy_mean": float(np.mean([item["accuracy"] for item in scores])),
        "accuracy_std": float(np.std([item["accuracy"] for item in scores], ddof=1)),
        "macro_f1_mean": float(np.mean([item["macro_f1"] for item in scores])),
        "macro_f1_std": float(np.std([item["macro_f1"] for item in scores], ddof=1)),
    }


def save_history(history: dict[str, list[float]], path: Path) -> None:
    plt.figure(figsize=(7.2, 4.2))
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    plt.plot(epochs, history["train_loss"], label="Обучающая выборка", linewidth=1.8)
    plt.plot(epochs, history["validation_loss"], label="Валидационная выборка", linewidth=1.8)
    plt.xlabel("Эпоха")
    plt.ylabel("Кросс-энтропия")
    plt.title("Динамика функции потерь нейронной сети")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_confusion(matrix: list[list[int]], path: Path) -> None:
    values = np.array(matrix)
    plt.figure(figsize=(5.8, 5.0))
    plt.imshow(values, cmap="Blues")
    plt.colorbar(label="Количество наблюдений")
    plt.xticks(range(3), ["Отчислен", "Обучается", "Выпускник"], rotation=20)
    plt.yticks(range(3), ["Отчислен", "Обучается", "Выпускник"])
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Фактический класс")
    plt.title("Матрица ошибок нейронной сети на тестовой выборке")
    for row in range(3):
        for column in range(3):
            plt.text(column, row, str(values[row, column]), ha="center", va="center", color="white" if values[row, column] > values.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Эксперимент по прогнозированию риска отчисления")
    parser.add_argument("--data", type=Path, help="Путь к исходному CSV или ZIP UCI")
    parser.add_argument("--url", default="", help="Прямая ссылка на ZIP; если не задана, используется локальный файл")
    parser.add_argument("--output", required=True, type=Path, help="Каталог результатов")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.url:
        downloaded = args.output / "downloaded_uci_source.zip"
        urllib.request.urlretrieve(args.url, downloaded)
        args.data = downloaded
    if args.data is None:
        parser.error("Укажите --data или --url.")
    started = time.perf_counter()

    x, y, feature_names, frame = load_dataset(args.data)
    train_indices, valid_indices, test_indices = stratified_split(y, (0.70, 0.15, 0.15), RANDOM_SEED)
    mean, scale = fit_scaler(x[train_indices])
    x_scaled = (x - mean) / scale
    train_x, valid_x, test_x = x_scaled[train_indices], x_scaled[valid_indices], x_scaled[test_indices]
    train_y, valid_y, test_y = y[train_indices], y[valid_indices], y[test_indices]

    linear_layers = [x.shape[1], 3]
    mlp_layers = [x.shape[1], 64, 32, 3]
    linear = train_one_model(linear_layers, train_x, train_y, valid_x, valid_y, epochs=260, seed=RANDOM_SEED)
    mlp = train_one_model(mlp_layers, train_x, train_y, valid_x, valid_y, epochs=360, seed=RANDOM_SEED)

    results = {
        "experiment": "Прогнозирование риска отчисления студентов",
        "seed": RANDOM_SEED,
        "source_file": args.data.name,
        "instances": int(len(frame)),
        "features": int(x.shape[1]),
        "feature_names": feature_names,
        "classes": {name: int((frame["Target"] == name).sum()) for name in CLASS_NAMES},
        "splits": {"train": int(len(train_indices)), "validation": int(len(valid_indices)), "test": int(len(test_indices))},
        "models": {},
    }
    for name, model in (("Линейная softmax-модель", linear), ("Нейронная сеть 36-64-32-3", mlp)):
        results["models"][name] = {
            "train": calculate_metrics(train_y, model.predict_proba(train_x)),
            "validation": calculate_metrics(valid_y, model.predict_proba(valid_x)),
            "test": calculate_metrics(test_y, model.predict_proba(test_x)),
            "epochs_completed": len(model.history["train_loss"]),
        }

    results["cross_validation"] = {
        "Линейная softmax-модель": cross_validate(x, y, linear_layers, epochs=160, seed=RANDOM_SEED),
        "Нейронная сеть 36-64-32-3": cross_validate(x, y, mlp_layers, epochs=220, seed=RANDOM_SEED),
    }
    results["training_seconds"] = float(time.perf_counter() - started)

    linear.save(args.output / "model1_linear.npz", mean, scale, feature_names)
    mlp.save(args.output / "model2_mlp.npz", mean, scale, feature_names)
    save_history(mlp.history, args.output / "training_history_mlp.png")
    save_confusion(results["models"]["Нейронная сеть 36-64-32-3"]["test"]["confusion_matrix"], args.output / "confusion_matrix_mlp.png")
    with (args.output / "experiment_results.json").open("w", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
