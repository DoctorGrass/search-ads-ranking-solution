# Ранжирование рекламных объявлений — решение (NDCG@10)

Решение соревнования по ранжированию объявлений внутри поисковой выдачи.
Каждая строка данных — пара (search_id, item_id). Целевое действие:
`0` — нет взаимодействия, `1` — открытие карточки, `3` — контакт.
Метрика — NDCG@10, усреднённый по поисковым сессиям, в которых есть хотя бы
одно целевое действие.

## Подход

- **Модель**: LightGBM, `objective=lambdarank`, группы обучения — `search_id`.
- **Метки**: `{0: 0, 1: 1, 3: 2}` при `label_gain=[0, 1, 3]`, т.е. вклад в NDCG
  «открытие» = 1, «контакт» = 3 — ровно как в метрике соревнования.
- **Валидация**: NDCG@10, усреднённый **только по сессиям с target > 0**
  (в точности метрика соревнования), разбиение по целым сессиям,
  early stopping по этой метрике.
- **Признаки** (строятся автоматически по типам колонок):
  - все столбцы, кроме идентификатора сессии и таргета;
  - категориальные колонки кодируются кодами, выученными на train;
    `item_id` тоже используется как категориальный признак — априорное
    качество объявления;
  - для числовых признаков — отклонение от среднего своей сессии и ранг
    внутри сессии (модель сравнивает объявления между собой);
  - размер сессии (`log1p`).
- **Прогноз**: скор модели для всех пар из теста (`submission.csv`), затем
  упаковка топ-10 каждой сессии в `submission-top10.txt` скриптом организаторов.

## Структура репозитория

| Файл | Назначение |
|---|---|
| `features.py` | загрузка данных и подготовка признаков (общий код) |
| `eda.py` | разведочный анализ данных (опционально) |
| `train.py` | обучение модели (LightGBM LambdaRank) |
| `make_submission.py` | скоринг теста, `submission.csv` + упаковка `submission-top10.txt` |
| `baseline_pctr.py` | простая базовая модель (сглаженный pCTR по item_id) |
| `run_all.sh` | полный пайплайн одной командой |
| `requirements.txt` | зависимости |

## Установка

Python 3.9+:

```bash
python3 -m venv .venv && source .venv/bin/activate   # опционально
pip install -r requirements.txt
```

## Данные

Положите файлы соревнования в папку `data/`, а скрипт упаковки организаторов
`pack_submission.py` — в корень репозитория:

```
data/train.csv              # обучающая выборка (или train.csv.gz)
data/test.csv.gz            # тестовая выборка (без target)
data/sample_submission.csv  # опционально
pack_submission.py          # скрипт упаковки организаторов
```

Колонки `search_id` / `item_id` / `target` определяются автоматически
(учитываются типичные варианты названий, регистр не важен). Если в данных
другие имена колонок — укажите их явно: `--search-col`, `--item-col`,
`--target-col`.

## Запуск

Полный пайплайн одной командой:

```bash
bash run_all.sh
```

или по шагам:

```bash
python3 eda.py                   # посмотреть на данные (опционально)
python3 train.py                 # -> model.txt, artifacts.json, categorical_maps.json
python3 make_submission.py       # -> submission.csv, submission-top10.txt
```

`make_submission.py` сам вызывает упаковщик, если `pack_submission.py` лежит
в корне репозитория (эквивалент ручной команды):

```bash
python pack_submission.py submission.csv --candidates data/test.csv.gz --output submission-top10.txt
```

Результаты:

- `submission.csv` — скоры всех пар теста (колонки `search_id, item_id, score`);
- `submission-top10.txt` — упакованный топ-10 по каждой сессии; **именно этот
  файл загружается на платформу**.

Основные параметры `train.py`: `--num-boost-round` (3000), `--early-stopping`
(200), `--valid-size` (0.2), `--seed`, `--no-item-id`, `--no-group-feats`.
Полный список: `python3 train.py --help`. Обучение идёт на CPU; время зависит
от объёма данных (от нескольких минут).

Для быстрой проверки пути отправки без обучения модели:

```bash
python3 baseline_pctr.py && python3 pack_submission.py submission.csv --candidates data/test.csv.gz --output submission-top10.txt
```

## Воспроизводимость

Гиперпараметры зафиксированы в коде, `seed` по умолчанию 20231213, разбиение
train/valid детерминировано — повторный запуск на тех же данных даёт ту же
модель и тот же файл прогнозов. Состав признаков и служебные имена колонок
сохраняются в `artifacts.json` и используются на этапе прогноза.

---

## English

LightGBM LambdaRank solution for the search-ads ranking competition.
Labels `{0, 1, 3}` are mapped to lambdarank labels `{0, 1, 2}` with
`label_gain=[0, 1, 3]`, so NDCG gains match the competition metric exactly
(open = 1, contact = 3). Training groups are `search_id` sessions; validation
is the competition NDCG@10 averaged only over sessions with at least one
positive target, used for early stopping. Features are built automatically
from all columns: categorical encoding fitted on train (including an
`item_id` prior), within-session deviation/rank features for numeric columns,
and session size. Prediction scores all test pairs into `submission.csv`;
the organizer's `pack_submission.py` then packs the top-10 per session into
`submission-top10.txt`.

Run: `pip install -r requirements.txt`, put the data into `data/` and the
organizer's `pack_submission.py` into the repo root, then `bash run_all.sh`.
