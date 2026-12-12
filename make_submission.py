#!/usr/bin/env python3
"""Формирование файла с прогнозами.

1) скорит ВСЕ пары (search_id, item_id) из теста обученной моделью;
2) пишет submission.csv с колонками search_id, item_id, score
   (score больше — выше позиция);
3) если в корне репозитория лежит pack_submission.py организаторов —
   упаковывает топ-10 каждой сессии в submission-top10.txt.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import (ITEM_COL_CANDIDATES, SEARCH_COL_CANDIDATES,
                      CategoricalEncoder, build_feature_matrix, find_column,
                      load_dataframe)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test", default="data/test.csv.gz")
    ap.add_argument("--model", default="model.txt")
    ap.add_argument("--artifacts", default="artifacts.json")
    ap.add_argument("--encoder", default="categorical_maps.json")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--packed-out", default="submission-top10.txt")
    ap.add_argument("--candidates", default=None,
                    help="файл кандидатов для упаковки (по умолчанию совпадает с --test)")
    ap.add_argument("--no-pack", action="store_true",
                    help="не вызывать pack_submission.py")
    ap.add_argument("--search-col", default=None)
    ap.add_argument("--item-col", default=None)
    args = ap.parse_args()

    with open(args.artifacts, encoding="utf-8") as f:
        art = json.load(f)
    model = lgb.Booster(model_file=args.model)
    encoder = CategoricalEncoder.load(args.encoder)

    print(f"Загрузка {args.test} ...")
    df = load_dataframe(args.test)
    sc = (args.search_col
          or (art["search_col"] if art["search_col"] in df.columns else None)
          or find_column(df, SEARCH_COL_CANDIDATES))
    ic = (args.item_col
          or (art["item_col"] if art["item_col"] in df.columns else None)
          or find_column(df, ITEM_COL_CANDIDATES))
    if sc is None or ic is None:
        raise KeyError(
            f"Не удалось определить search_id/item_id в тесте: {list(df.columns)}"
        )

    X = build_feature_matrix(df, art["cat_cols"], art["num_cols"], sc,
                             group_feats=art.get("group_feats", True))
    X = encoder.transform(X)
    X = X[art["feature_names"]]

    print(f"Скоринг {len(df):,} строк ({df[sc].nunique():,} сессий) ...")
    scores = np.asarray(model.predict(X), dtype=float)
    bad = ~np.isfinite(scores)
    if bad.any():
        print(f"Предупреждение: {int(bad.sum())} некорректных скоров заменено нулём")
        scores[bad] = 0.0

    out = pd.DataFrame({"search_id": df[sc].to_numpy(),
                        "item_id": df[ic].to_numpy(),
                        "score": scores})
    out = out.sort_values(["search_id", "item_id"], kind="mergesort")
    out.to_csv(args.out, index=False)
    print(f"Сохранено {args.out}: {len(out):,} строк")

    if args.no_pack:
        return
    candidates = args.candidates or args.test
    if not os.path.exists("pack_submission.py"):
        print("pack_submission.py не найден в корне репозитория — упаковка пропущена.")
        print("Скачайте скрипт упаковки организаторов, положите в корень и выполните:")
        print(f"  python pack_submission.py {args.out} --candidates {candidates} "
              f"--output {args.packed_out}")
        return
    cmd = [sys.executable, "pack_submission.py", args.out,
           "--candidates", candidates, "--output", args.packed_out]
    print("Упаковка:", " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        sys.exit(result.returncode)
    print(f"Готово: {args.packed_out} — этот файл загружается на платформу.")


if __name__ == "__main__":
    main()
