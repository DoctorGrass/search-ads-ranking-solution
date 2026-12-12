#!/usr/bin/env python3
"""Быстрый бейзлайн без LightGBM: сглаженный pCTR по item_id.

score = (сумма целевых действий объявления + alpha * p_global) / (показы + alpha).
Незнакомые объявления получают глобальный pCTR. Полезен, чтобы проверить весь
путь отправки (submission.csv -> pack_submission.py) до обучения основной
модели.
"""
from __future__ import annotations

import argparse

import pandas as pd

from features import (ITEM_COL_CANDIDATES, SEARCH_COL_CANDIDATES, find_column,
                      load_dataframe, resolve_key_columns)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv.gz")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--alpha", type=float, default=20.0,
                    help="сила сглаживания к глобальному pCTR")
    ap.add_argument("--search-col", default=None)
    ap.add_argument("--item-col", default=None)
    ap.add_argument("--target-col", default=None)
    args = ap.parse_args()

    train = load_dataframe(args.train)
    sc, ic, tc = resolve_key_columns(
        train, args.search_col, args.item_col, args.target_col)
    if tc is None:
        raise KeyError(f"Не найдена колонка target: {list(train.columns)}")

    pos = (pd.to_numeric(train[tc]) > 0).astype(float)
    global_ctr = float(pos.mean())
    stats = (pd.DataFrame({"item": train[ic].to_numpy(), "pos": pos.to_numpy()})
             .groupby("item").agg(pos_sum=("pos", "sum"), shows=("pos", "size")))
    stats["score"] = (stats["pos_sum"] + args.alpha * global_ctr) / \
                     (stats["shows"] + args.alpha)

    test = load_dataframe(args.test)
    sc_t = sc if sc in test.columns else find_column(test, SEARCH_COL_CANDIDATES)
    ic_t = ic if ic in test.columns else find_column(test, ITEM_COL_CANDIDATES)
    if sc_t is None or ic_t is None:
        raise KeyError(
            f"Не удалось определить search_id/item_id в тесте: {list(test.columns)}"
        )

    merged = test[[sc_t, ic_t]].merge(
        stats[["score"]], left_on=ic_t, right_index=True, how="left")
    scores = merged["score"].fillna(global_ctr).to_numpy()

    out = pd.DataFrame({"search_id": test[sc_t].to_numpy(),
                        "item_id": test[ic_t].to_numpy(),
                        "score": scores})
    out.to_csv(args.out, index=False)
    print(f"Глобальный pCTR: {global_ctr:.4f}")
    print(f"Сохранено {args.out}: {len(out):,} строк, "
          f"{out['search_id'].nunique():,} сессий")


if __name__ == "__main__":
    main()
