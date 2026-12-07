"""Схема исходного набора и проверяемые настройки эксперимента."""

from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UCI_URL = "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip"
UCI_PAGE = "https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success"
CLASS_NAMES = ("Dropout", "Enrolled", "Graduate")
MODEL_FILES = {
    "numeric_linear": "model1_numeric_linear.npz",
    "numeric_mlp": "model2_numeric_mlp.npz",
    "onehot_linear": "model3_onehot_linear.npz",
    "onehot_mlp": "model4_onehot_mlp.npz",
}
CLASS_LABELS = {
    "Dropout": "Прекратил обучение",
    "Enrolled": "Продолжает обучение",
    "Graduate": "Выпускник",
}
FEATURES = (
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "Age at enrollment",
    "International",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
)
CATEGORICAL_FEATURES = (
    "Marital status",
    "Application mode",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
)
BINARY_FEATURES = (
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
)
TEMPORAL_NOTE = (
    "Модель использует сведения первого и второго семестров. Это ретроспективная классификация UCI, "
    "а не подтверждённый прогноз на момент поступления. Оценки softmax не откалиброваны для МУИВ."
)
MAX_SOURCE_BYTES = 25 * 1024 * 1024
MAX_MODEL_BYTES = 25 * 1024 * 1024
MAX_ROWS = 100_000


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    folds: int = 3
    linear_epochs: int = 260
    mlp_epochs: int = 360
    cv_epochs: int = 180
    batch_size: int = 128
    patience: int = 30
    learning_rate: float = 0.001
    l2: float = 0.0001

    def validate(self) -> None:
        if not 0 < self.train_ratio < 1:
            raise ValueError("Обучающая доля должна находиться между 0 и 1.")
        if not 0 < self.validation_ratio < 1 - self.train_ratio:
            raise ValueError("Нужны непустые обучающая, валидационная и тестовая части.")
        for name in ("folds", "linear_epochs", "mlp_epochs", "cv_epochs", "batch_size", "patience"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"Настройка {name} должна быть положительным целым числом.")
        if self.folds < 2:
            raise ValueError("Для кросс-валидации нужны хотя бы два блока.")
        if not 0 < self.learning_rate <= 1:
            raise ValueError("Шаг обучения должен находиться в интервале (0; 1].")
        if not 0 <= self.l2 <= 1:
            raise ValueError("Коэффициент L2 должен находиться в интервале [0; 1].")

    def to_dict(self) -> dict:
        return asdict(self)
