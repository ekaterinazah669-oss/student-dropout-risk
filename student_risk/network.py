"""Автор: Захарова Екатерина Теймуразовна.

Тема: Разработка интеллектуальной системы прогнозирования риска отчисления
студентов на основе нейронной сети.
Полносвязная сеть NumPy: ReLU, softmax, Adam, L2 и ранняя остановка.
"""

from dataclasses import dataclass
from threading import Event
from typing import Callable

import numpy as np

from .data import DataError, check_cancelled
from .metrics import checked_probabilities, checked_target


def softmax(logits: np.ndarray) -> np.ndarray:
    if not np.isfinite(logits).all():
        raise DataError("Переполнение при расчёте сети: проверьте масштаб входных значений.")
    shifted = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


@dataclass
class NeuralNetwork:
    layer_sizes: list[int]
    seed: int = 42
    learning_rate: float = 0.001
    l2: float = 0.0001

    def __post_init__(self) -> None:
        if (
            not isinstance(self.layer_sizes, list)
            or not 2 <= len(self.layer_sizes) <= 8
            or self.layer_sizes[-1] != 3
        ):
            raise DataError("Нужны входной слой и выход из трёх классов.")
        if any(not isinstance(size, int) or size <= 0 or size > 4096 for size in self.layer_sizes):
            raise DataError("Недопустимый размер слоя.")
        if sum(a * b + b for a, b in zip(self.layer_sizes[:-1], self.layer_sizes[1:])) > 2_000_000:
            raise DataError("Модель превышает допустимое число параметров учебной версии.")
        rng = np.random.default_rng(self.seed)
        self.weights = []
        self.biases = []
        for inputs, outputs in zip(self.layer_sizes[:-1], self.layer_sizes[1:], strict=True):
            self.weights.append(rng.normal(0.0, np.sqrt(2.0 / inputs), size=(inputs, outputs)))
            self.biases.append(np.zeros((1, outputs)))
        self.history = {"train_loss": [], "validation_loss": []}
        self.best_epoch = 0

    def _forward(self, x: np.ndarray) -> tuple[list, list]:
        activations = [x]
        preactivations = []
        value = x
        with np.errstate(over="raise", invalid="raise"):
            try:
                for i, (weight, bias) in enumerate(zip(self.weights, self.biases, strict=True)):
                    z = value @ weight + bias
                    preactivations.append(z)
                    value = softmax(z) if i == len(self.weights) - 1 else np.maximum(z, 0.0)
                    activations.append(value)
            except FloatingPointError as error:
                raise DataError("Переполнение чисел при расчёте сети.") from error
        return activations, preactivations

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if (
            x.ndim != 2
            or not len(x)
            or x.shape[1] != self.layer_sizes[0]
            or not np.isfinite(x).all()
        ):
            raise DataError("Недопустимые размеры или значения входной матрицы сети.")
        return checked_probabilities(self._forward(x)[0][-1])

    def loss(self, x: np.ndarray, y: np.ndarray) -> float:
        probabilities = self.predict_proba(x)
        y = checked_target(y, len(x))
        chosen = np.clip(probabilities[np.arange(len(y)), y], 1e-12, 1.0)
        penalty = 0.5 * self.l2 * sum(float(np.sum(weight * weight)) for weight in self.weights)
        return float(-np.log(chosen).mean() + penalty)

    def gradients(self, x: np.ndarray, y: np.ndarray) -> tuple[list, list]:
        activations, preactivations = self._forward(x)
        gradient = activations[-1].copy()
        # Производная softmax + кросс-энтропия: p - one_hot(y).
        gradient[np.arange(len(y)), y] -= 1.0
        gradient /= len(y)
        gradients_w = [np.empty_like(weight) for weight in self.weights]
        gradients_b = [np.empty_like(bias) for bias in self.biases]
        for i in reversed(range(len(self.weights))):
            # L2 добавляется только к весам; смещения не штрафуются.
            gradients_w[i] = activations[i].T @ gradient + self.l2 * self.weights[i]
            gradients_b[i] = gradient.sum(axis=0, keepdims=True)
            if i:
                gradient = (gradient @ self.weights[i].T) * (preactivations[i - 1] > 0)
        return gradients_w, gradients_b

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_valid: np.ndarray,
        y_valid: np.ndarray,
        epochs: int,
        batch_size: int = 128,
        patience: int = 30,
        cancel: Event | None = None,
        progress: Callable[[dict], None] | None = None,
    ) -> "NeuralNetwork":
        self.predict_proba(x_train)
        self.predict_proba(x_valid)
        checked_target(y_train, len(x_train))
        checked_target(y_valid, len(x_valid))
        if min(epochs, batch_size, patience) < 1:
            raise DataError("Число эпох, размер пакета и patience должны быть положительными.")
        self.history = {"train_loss": [], "validation_loss": []}
        rng = np.random.default_rng(self.seed)
        moment_w = [np.zeros_like(w) for w in self.weights]
        velocity_w = [np.zeros_like(w) for w in self.weights]
        moment_b = [np.zeros_like(b) for b in self.biases]
        velocity_b = [np.zeros_like(b) for b in self.biases]
        beta1, beta2 = 0.9, 0.999
        step = 0
        best_loss = float("inf")
        best_parameters = None
        remaining = patience
        for epoch in range(1, epochs + 1):
            check_cancelled(cancel)
            order = rng.permutation(len(x_train))
            for start in range(0, len(order), batch_size):
                check_cancelled(cancel)
                step += 1
                batch = order[start : start + batch_size]
                gradients_w, gradients_b = self.gradients(x_train[batch], y_train[batch])
                for i in range(len(self.weights)):
                    # Adam хранит первый и второй моменты градиента и исправляет их смещение.
                    moment_w[i] = beta1 * moment_w[i] + (1 - beta1) * gradients_w[i]
                    velocity_w[i] = beta2 * velocity_w[i] + (1 - beta2) * gradients_w[i] ** 2
                    moment_b[i] = beta1 * moment_b[i] + (1 - beta1) * gradients_b[i]
                    velocity_b[i] = beta2 * velocity_b[i] + (1 - beta2) * gradients_b[i] ** 2
                    corrected_mw = moment_w[i] / (1 - beta1**step)
                    corrected_vw = velocity_w[i] / (1 - beta2**step)
                    corrected_mb = moment_b[i] / (1 - beta1**step)
                    corrected_vb = velocity_b[i] / (1 - beta2**step)
                    self.weights[i] -= (
                        self.learning_rate * corrected_mw / (np.sqrt(corrected_vw) + 1e-8)
                    )
                    self.biases[i] -= (
                        self.learning_rate * corrected_mb / (np.sqrt(corrected_vb) + 1e-8)
                    )
            train_loss = self.loss(x_train, y_train)
            validation_loss = self.loss(x_valid, y_valid)
            self.history["train_loss"].append(train_loss)
            self.history["validation_loss"].append(validation_loss)
            if validation_loss < best_loss - 1e-5:
                best_loss = validation_loss
                self.best_epoch = epoch
                best_parameters = (
                    [w.copy() for w in self.weights],
                    [b.copy() for b in self.biases],
                )
                remaining = patience
            else:
                remaining -= 1
            if progress and (epoch == 1 or epoch % 10 == 0 or remaining <= 0):
                progress(
                    {
                        "epoch": epoch,
                        "max_epochs": epochs,
                        "train_loss": train_loss,
                        "validation_loss": validation_loss,
                        "best_epoch": self.best_epoch,
                    }
                )
            if remaining <= 0:
                break
        if best_parameters is not None:
            self.weights, self.biases = best_parameters
        return self
