# Прогнозирование риска отчисления студентов

Учебный прототип по теме ВКР Захаровой Екатерины Теймуразовны. Программа обучает и сравнивает линейную softmax-модель и многослойную нейронную сеть на наборе UCI Predict Students' Dropout and Academic Success. Модель выдает вероятность класса Dropout. Решение о дальнейших действиях принимает сотрудник университета.

## Состав

- `main.py` — русскоязычный графический интерфейс.
- `train_model.py` — воспроизводимое обучение, трехблочная кросс-валидация и сохранение результатов.
- `artifacts/model1_linear.npz` — линейная модель сравнения.
- `artifacts/model2_mlp.npz` — нейронная сеть 36-64-32-3.
- `artifacts/experiment_results.json` — фактические метрики эксперимента.
- `artifacts/training_history_mlp.png` — динамика функции потерь.
- `artifacts/confusion_matrix_mlp.png` — матрица ошибок на тестовой выборке.
- `data/uci_students.zip` — исходный ZIP, приложенный к заданию.

## Установка и запуск

1. Создайте виртуальное окружение Python 3.11 или новее.
2. Установите зависимости: `pip install -r requirements.txt`.
3. Запустите интерфейс: `python main.py`.
4. В интерфейсе выберите исходный ZIP или CSV и одну из моделей из каталога `artifacts`.

Кнопка «Скачать набор UCI» загружает исходный ZIP по прямой ссылке UCI. Тот же режим доступен из командной строки:

`python train_model.py --url "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip" --output artifacts`

Для повторения эксперимента выполните:

`python train_model.py --data "data/uci_students.zip" --output artifacts`

## Источник данных

UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

Набор содержит сведения другого вуза. Результаты учебного эксперимента нельзя переносить на студентов МУИВ без локальной проверки качества, анализа смещения и утвержденного регламента использования.
