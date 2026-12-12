#!/usr/bin/env python3
"""Общий код пайплайна: загрузка данных, служебные колонки, подготовка признаков.

Модуль используется и при обучении (train.py), и при генерации прогнозов
(make_submission.py, baseline_pctr.py). Единая точка подготовки признаков
гарантирует, что train и test преобразуются одинаково.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

# Типичные названия служебных колонок (регистр не учитывается).
SEARCH_COL_CANDIDATES = ["search_id", "searchid", "query_id", "srch_id", "sid"]
ITEM_COL_CANDIDATES = ["item_id", "itemid", "ad_id", "offer_id", "object_id", "oid"]
TARGET_COL_CANDIDATES = ["target", "label", "y"]

# Целевое действие -> метка lambdarank; LABEL_GAIN задаёт вклад метки в NDCG:
# 0 — нет взаимодействия, 1 — открытие карточки, 3 — контакт.
TARGET_TO_LABEL = {0: 0, 1: 1, 3: 2}
LABEL_GAIN = [0, 1, 3]

MAX_CATEGORIAL_CARDINALITY = 200_000  # строки с большей уникальностью не используются
LOW_CARDINALITY_NUMERIC = 32          # числа с малой уникальностью -> категория
MAX_ITEM_ID_CARDINALITY = 1_000_000   # предел кардинальности item_id-признака
MAX_GROUP_FEATURE_COLS = 50           # сколько числовых признаков обогащаем групповыми


def load_dataframe(path: str) -> pd.DataFrame:
    """Читает csv / csv.gz / tsv(.gz) / parquet по расширению."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл не найден: {path}")
    lower = path.lower()
    if lower.endswith((".parquet", ".pq")):
        try:
            return pd.read_parquet(path)
        except ImportError as exc:  # pyarrow не установлен
            raise RuntimeError("Для parquet выполните: pip install pyarrow") from exc
    sep = "\t" if ".tsv" in lower else ","
    compression = "gzip" if lower.endswith(".gz") else None
    try:
        return pd.read_csv(path, sep=sep, compression=compression, low_memory=False)
    except (pd.errors.ParserError, UnicodeDecodeError):
        return pd.read_csv(path, sep=None, engine="python")


def find_column(df: pd.DataFrame, candidates, override=None):
    """Ищет колонку по списку типичных имён (без учёта регистра)."""
    if override is not None:
        if override not in df.columns:
            raise KeyError(
                f"Колонки {override!r} нет в данных. Доступные: {list(df.columns)}"
            )
        return override
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lookup:
            return lookup[cand]
    return None


def resolve_key_columns(df, search_col=None, item_col=None, target_col=None):
    """Определяет (search_id, item_id, target); target в тесте может отсутствовать."""
    sc = find_column(df, SEARCH_COL_CANDIDATES, search_col)
    ic = find_column(df, ITEM_COL_CANDIDATES, item_col)
    tc = find_column(df, TARGET_COL_CANDIDATES, target_col)
    if sc is None:
        raise KeyError(
            f"Не удалось определить колонку search_id. Колонки: {list(df.columns)}. "
            "Укажите --search-col."
        )
    if ic is None:
        raise KeyError(
            f"Не удалось определить колонку item_id. Колонки: {list(df.columns)}. "
            "Укажите --item-col."
        )
    return sc, ic, tc


def targets_to_labels(series: pd.Series) -> np.ndarray:
    """{0, 1, 3} -> {0, 1, 2} (метки lambdarank; вклад в NDCG задаёт LABEL_GAIN)."""
    vals = pd.to_numeric(series, errors="coerce")
    if vals.isna().any():
        raise ValueError("В target есть пропущенные или нечисловые значения.")
    rounded = np.round(vals.to_numpy()).astype(int)
    unknown = set(np.unique(rounded)) - set(TARGET_TO_LABEL)
    if unknown:
        raise ValueError(
            f"Неожиданные значения target: {sorted(unknown)}; ожидались 0/1/3."
        )
    return pd.Series(rounded).map(TARGET_TO_LABEL).to_numpy().astype(int)


def select_feature_columns(df, search_col, item_col, target_col, use_item_id=True):
    """Разбивает колонки данных на (категориальные, числовые, пропущенные).

    Идентификатор сессии и таргет не используются как признаки. item_id по
    умолчанию идёт категориальным признаком (априорное качество объявления).
    """
    exclude = {search_col, target_col}
    cat_cols, num_cols, dropped = [], [], []
    for c in df.columns:
        if c == item_col:
            if use_item_id:
                (cat_cols if df[c].nunique(dropna=True) <= MAX_ITEM_ID_CARDINALITY
                 else dropped).append(c)
            continue
        if c in exclude:
            continue
        s = df[c]
        if (pd.api.types.is_bool_dtype(s) or pd.api.types.is_object_dtype(s)
                or str(s.dtype) == "string"):
            (cat_cols if s.nunique(dropna=True) <= MAX_CATEGORIAL_CARDINALITY
             else dropped).append(c)
        elif pd.api.types.is_numeric_dtype(s):
            (cat_cols if s.nunique(dropna=True) <= LOW_CARDINALITY_NUMERIC
             else num_cols).append(c)
        elif pd.api.types.is_datetime64_any_dtype(s):
            num_cols.append(c)
        else:
            dropped.append(c)
    return cat_cols, num_cols, dropped


def _canonical_values(series: pd.Series) -> pd.Series:
    """Стабильные строковые ключи категорий: 1 и 1.0 -> '1', 1.5 -> '1.5'."""
    if pd.api.types.is_float_dtype(series):
        integral = series.notna() & np.isfinite(series) & (series == series.round())
        head = series.where(integral).astype("Int64").astype("string")
        return head.fillna(series.astype("string"))
    return series.astype(str)


class CategoricalEncoder:
    """Кодирует категории целыми кодами; словари выучиваются только на train.

    Код 0 зарезервирован под отсутствующие/незнакомые значения, поэтому все
    коды неотрицательны (требование LightGBM к категориальным признакам).
    """

    def __init__(self, maps=None):
        self.maps = dict(maps or {})

    def fit(self, df: pd.DataFrame, columns) -> "CategoricalEncoder":
        self.maps = {}
        for c in columns:
            vals = [str(v) for v in _canonical_values(df[c].dropna()).unique()]
            self.maps[str(c)] = {v: i for i, v in enumerate(sorted(set(vals)))}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c, mapping in self.maps.items():
            if c not in out.columns:
                out[c] = 0
                continue
            codes = _canonical_values(out[c]).map(mapping)
            out[c] = codes.fillna(-1).astype("int32") + 1
        return out

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.maps, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "CategoricalEncoder":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))


def build_feature_matrix(df, cat_cols, num_cols, search_col, group_feats=True):
    """Матрица признаков: выбранные колонки + внутригрупповые статистики.

    Всегда добавляется признак «размер сессии» (log1p). При group_feats=True
    числовые признаки получают отклонение от среднего своей сессии и ранг
    внутри сессии — это позволяет модели сравнивать объявления друг с другом,
    а не только по абсолютным значениям.
    """
    cat_cols, num_cols = list(cat_cols), list(num_cols)
    missing = [c for c in cat_cols + num_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"В данных нет колонок, использованных при обучении: {missing}"
        )

    X = df[cat_cols + num_cols].copy()
    for c in num_cols:
        if pd.api.types.is_datetime64_any_dtype(X[c]):
            X[c] = X[c].astype("int64") // 1_000_000_000

    sessions = df[search_col]
    X["group_size_log"] = np.log1p(sessions.map(sessions.value_counts()).astype(float))

    if group_feats:
        for c in num_cols[:MAX_GROUP_FEATURE_COLS]:
            grouped = X.groupby(sessions, sort=False)[c]
            mean = grouped.transform("mean")
            std = grouped.transform("std")
            X[c + "_gnorm"] = ((X[c] - mean) / std.replace(0.0, np.nan)).fillna(0.0)
            X[c + "_grank"] = grouped.rank(pct=True).fillna(0.5)
    return X
