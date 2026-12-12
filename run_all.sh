#!/usr/bin/env bash
# Полный пайплайн решения: EDA -> обучение модели -> файл прогнозов.
# Перед запуском: данные в data/, pack_submission.py (скрипт организаторов) в корне.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if command -v python3 >/dev/null 2>&1; then PY=python3; else PY=python; fi
fi

TRAIN="$(ls data/train.csv data/train.csv.gz data/train.tsv data/train.tsv.gz 2>/dev/null | head -n 1 || true)"
TEST="$(ls data/test.csv data/test.csv.gz data/test.tsv data/test.tsv.gz 2>/dev/null | head -n 1 || true)"
if [ -z "$TRAIN" ]; then echo "Ошибка: не найден data/train.csv(.gz)"; exit 1; fi
if [ -z "$TEST" ]; then echo "Ошибка: не найден data/test.csv(.gz)"; exit 1; fi

"$PY" eda.py --train "$TRAIN" || echo "EDA завершился с ошибкой, продолжаем"
"$PY" train.py --train "$TRAIN"
"$PY" make_submission.py --test "$TEST"

echo "Готово. Файл для отправки на платформу: submission-top10.txt"
