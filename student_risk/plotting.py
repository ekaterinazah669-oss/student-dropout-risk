"""Графики фактических результатов; подходит для скрипта и ноутбука."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import CLASS_LABELS, CLASS_NAMES


def save_history(history: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], label="Обучающая часть")
    ax.plot(epochs, history["validation_loss"], label="Валидационная часть")
    ax.set(xlabel="Эпоха", ylabel="Кросс-энтропия + L2", title="Функция потерь нейронной сети")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_confusion(matrix: list, path: Path) -> None:
    values = np.asarray(matrix)
    labels = [CLASS_LABELS[name] for name in CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    im = ax.imshow(values, cmap="Blues")
    ax.set_xticks(range(3), labels, rotation=15, ha="right")
    ax.set_yticks(range(3), labels)
    ax.set(
        xlabel="Предсказанный класс",
        ylabel="Фактический класс",
        title="Матрица ошибок нейронной сети\nна фиксированной тестовой части",
    )
    for row in range(3):
        for col in range(3):
            ax.text(
                col,
                row,
                str(values[row, col]),
                ha="center",
                va="center",
                color="white" if values[row, col] > values.max() / 2 else "black",
            )
    fig.colorbar(im, ax=ax, label="Число записей")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_comparison(results: dict, path: Path) -> None:
    names = list(results["models"])
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for ax, metric, title in zip(
        axes, ["accuracy", "macro_f1"], ["Accuracy", "Macro F1"], strict=True
    ):
        scores = [results["models"][name]["test"][metric] for name in names]
        bars = ax.bar(x, scores, color=["#9aa9bb", "#527aa5", "#94baa2", "#368b6c"])
        ax.set_xticks(x, [name.replace("_", "\n") for name in names], fontsize=9)
        ax.set(ylim=(0, 1), title=title, ylabel="Значение на тесте")
        for bar, value in zip(bars, scores, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}", ha="center")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Сравнение кодирования признаков и моделей")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_class_distribution(classes: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    names = list(classes)
    values = [classes[name] for name in names]
    bars = ax.bar([CLASS_LABELS[name] for name in names], values, color="#527aa5")
    for bar, value in zip(bars, values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 15, str(value), ha="center")
    ax.set(ylabel="Число записей", title="Распределение исходов в UCI 697")
    ax.margins(y=0.15)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
