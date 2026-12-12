#!/usr/bin/env python3
"""Разведочный анализ обучающих данных.

Показывает размеры поисковых сессий, распределение target, долю сессий,
участвующих в метрике NDCG@10, и краткую сводку по признакам.
Отчёт дублируется в файл eda_report.txt.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from features import load_dataframe, resolve_key_columns


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--search-col", default=None)
    ap.add_argument("--item-col", default=None)
    ap.add_argument("--target-col", default=None)
    ap.add_argument("--report", default="eda_report.txt")
    args = ap.parse_args()

    lines = []

    def echo(text=""):
        print(text)
        lines.append(str(text))

    df = load_dataframe(args.train)
    sc, ic, tc = resolve_key_columns(
        df, args.search_col, args.item_col, args.target_col)
    if tc is None:
        raise KeyError(f"Не найдена колонка target: {list(df.columns)}")
    target = pd.to_numeric(df[tc])

    echo(f"Файл: {args.train}")
    echo(f"Строк: {len(df):,}; колонок: {len(df.columns)}")
    echo(f"search={sc!r}, item={ic!r}, target={tc!r}")
    echo()
    echo("Колонки и типы:")
    for c in df.columns:
        echo(f"  {c}: {df[c].dtype} (уникальных значений: {df[c].nunique(dropna=True):,})")
    echo()

    sizes = df.groupby(sc).size()
    echo("Размер поисковой сессии (объявлений в выдаче):")
    echo(sizes.describe(percentiles=[0.5, 0.9, 0.99]).to_string())
    echo(f"Доля сессий из одного объявления: {(sizes == 1).mean():.1%}")
    echo()

    echo("Распределение target:")
    for value, cnt in target.value_counts().sort_index().items():
        echo(f"  {value}: {cnt:,} ({cnt / len(df):.2%})")
    echo()

    per_group_max = target.groupby(df[sc]).max()
    n_pos = int((per_group_max > 0).sum())
    n_groups = len(per_group_max)
    echo(f"Сессий с target > 0 (только они участвуют в NDCG@10): "
         f"{n_pos:,} из {n_groups:,} ({n_pos / n_groups:.1%})")
    contact_any = (target == 3).groupby(df[sc]).max()
    echo(f"Сессий с контактом (target = 3): {int(contact_any.sum()):,}")
    echo()

    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                if c not in (sc, ic, tc)]
    echo("Числовые признаки (кратко):")
    if num_cols:
        echo(df[num_cols].describe().T.to_string())
    else:
        echo("  (числовых признаков нет)")

    with open(args.report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nОтчёт сохранён: {args.report}")


if __name__ == "__main__":
    main()
