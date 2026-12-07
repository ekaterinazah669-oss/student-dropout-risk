"""Автор: Захарова Екатерина Теймуразовна. Точка входа оконного приложения."""

from student_risk.gui import Application, launch
from student_risk.model import SavedModel

__all__ = ["Application", "SavedModel", "launch"]

if __name__ == "__main__":
    launch()
