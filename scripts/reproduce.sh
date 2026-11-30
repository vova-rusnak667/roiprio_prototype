#!/usr/bin/env bash
# Повне відтворення експериментів розділу 3 з нуля:
# завантаження даних -> напівсинтетичний набір -> навчання -> вимірювання.
# Орієнтовний час на CPU з 2 ядрами: 3–4 год (найдовші етапи – кешування
# ознак DINOv2 та обробка тестової вибірки в двох режимах).
# Вимірювання часу слід виконувати без сторонніх навантажень на процесор.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
mkdir -p results

bash scripts/download_models.sh
bash scripts/download_data.sh

# 1. Напівсинтетичний набір: train 400, val 100, test 300 кадрів (фіксовані зерна)
for s in train val test; do $PY -m roiprio.synth $s; done

# 2. Модель інформативності комірок (artifacts/informativeness.json, cells_train.npz)
$PY -m roiprio.train | tee results/train_cells.log

# 3. Гібридний аналізатор DINOv2-S + бустинг, вибір порогу на val (artifacts/analyzer.pkl)
$PY -m roiprio.train_an | tee results/train_an.log
grep '^t=' results/train_an.log > results/val_threshold.txt || true

# 4. Калібрування порогу tau адаптивного відбору (results/val_tau.csv)
$PY -m roiprio.experiments tau

# 5. Основний експеримент на валідаційній і тестовій вибірках
$PY -m roiprio.experiments val
$PY -m roiprio.experiments test

# 6. Допоміжна статистика та залежність часу від роздільної здатності
$PY -m roiprio.experiments extra test
$PY -m roiprio.experiments res

# 7. Зведені показники для таблиць і рисунків розділу 3
$PY scripts/summarize.py
