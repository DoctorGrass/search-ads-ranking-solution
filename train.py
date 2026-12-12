#!/usr/bin/env python3
"""Обучение модели ранжирования объявлений (LightGBM, objective=lambdarank).

Соответствие метрике соревнования:
  * метки: {0: 0, 1: 1, 3: 2} при label_gain=[0, 1, 3] — вклад в NDCG:
    «открытие карточки» = 1, «контакт» = 3;
  * группы обучения — search_id;
  * валидационная метрика — NDCG@10, усреднённый только по сессиям,
    в которых есть хотя бы одно целевое действие (как в метрике соревнования).

Артефакты: model.txt, categorical_maps.json, artifacts.json.
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import (LABEL_GAIN, TARGET_TO_LABEL, CategoricalEncoder,
                      build_feature_matrix, load_dataframe, resolve_key_columns,
                      select_feature_columns, targets_to_labels)


def competition_ndcg10(labels, scores, group_sizes) -> float:
    """NDCG@10, усреднённый только по группам с хотя бы одним target > 0."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    group_sizes = np.asarray(group_sizes, dtype=int)
    assert len(labels) == len(scores) == int(group_sizes.sum())

    gains = np.asarray(LABEL_GAIN, dtype=float)[labels]
    gid = np.repeat(np.arange(len(group_sizes)), group_sizes)
    frame = pd.DataFrame({"gid": gid, "g": gains, "s": scores})
    frame = frame[frame.groupby("gid")["g"].transform("sum") > 0]
    if frame.empty:
        return 0.0

    ranked = frame.sort_values(["gid", "s"], ascending=[True, False], kind="mergesort")
    ranked["r"] = ranked.groupby("gid").cumcount()
    top = ranked[ranked["r"] < 10]
    dcg = (top["g"] / np.log2(top["r"] + 2.0)).groupby(top["gid"]).sum()

    ideal = frame.sort_values(["gid", "g"], ascending=[True, False], kind="mergesort")
    ideal["r"] = ideal.groupby("gid").cumcount()
    top_ideal = ideal[ideal["r"] < 10]
    idcg = (top_ideal["g"] / np.log2(top_ideal["r"] + 2.0)).groupby(top_ideal["gid"]).sum()

    return float((dcg / idcg).mean())


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="data/train.csv",
                    help="обучающая выборка: csv / csv.gz / tsv(.gz) / parquet")
    ap.add_argument("--search-col", default=None,
                    help="имя колонки search_id (по умолчанию определяется автоматически)")
    ap.add_argument("--item-col", default=None,
                    help="имя колонки item_id (по умолчанию определяется автоматически)")
    ap.add_argument("--target-col", default=None,
                    help="имя колонки target (по умолчанию определяется автоматически)")
    ap.add_argument("--valid-size", type=float, default=0.2,
                    help="доля сессий, уходящих в валидацию")
    ap.add_argument("--seed", type=int, default=20231213)
    ap.add_argument("--no-item-id", action="store_true",
                    help="не использовать item_id как признак")
    ap.add_argument("--no-group-feats", action="store_true",
                    help="не добавлять внутригрупповые признаки")
    ap.add_argument("--num-boost-round", type=int, default=3000)
    ap.add_argument("--early-stopping", type=int, default=200)
    ap.add_argument("--out-model", default="model.txt")
    args = ap.parse_args()

    print(f"Загрузка {args.train} ...")
    df = load_dataframe(args.train)
    search_col, item_col, target_col = resolve_key_columns(
        df, args.search_col, args.item_col, args.target_col)
    if target_col is None:
        raise KeyError(
            f"Не найдена колонка target. Колонки: {list(df.columns)}. Укажите --target-col."
        )

    # строки одной сессии должны идти подряд — стабильная сортировка по search_id
    df = df.sort_values(search_col, kind="mergesort").reset_index(drop=True)
    labels = targets_to_labels(df[target_col])
    print(f"search={search_col!r}, item={item_col!r}, target={target_col!r}")
    print(f"строк: {len(df):,}; сессий: {df[search_col].nunique():,}")
    print(f"распределение меток 0/1/2 (target 0/1/3): "
          f"{np.bincount(labels, minlength=3).tolist()}")

    cat_cols, num_cols, dropped = select_feature_columns(
        df, search_col=search_col, item_col=item_col, target_col=target_col,
        use_item_id=not args.no_item_id)
    print(f"категориальных признаков: {len(cat_cols)}, числовых: {len(num_cols)}")
    if dropped:
        print(f"пропущенные колонки (слишком высокая уникальность/тип): {dropped}")

    X = build_feature_matrix(df, cat_cols, num_cols, search_col,
                             group_feats=not args.no_group_feats)
    encoder = CategoricalEncoder().fit(X, cat_cols)
    X = encoder.transform(X)
    feature_names = list(X.columns)
    print(f"итоговых признаков: {len(feature_names)}")

    # детерминированное разбиение train/valid по целым сессиям
    rng = np.random.RandomState(args.seed)
    sessions = df[search_col].unique()
    rng.shuffle(sessions)
    n_valid = max(1, int(len(sessions) * args.valid_size))
    valid_sessions = set(sessions[:n_valid])
    is_valid = df[search_col].isin(valid_sessions).to_numpy()
    if is_valid.all() or (~is_valid).all():
        raise ValueError("Слишком мало поисковых сессий для разбиения train/valid.")

    def group_sizes(mask):
        s = df.loc[mask, search_col]
        return s.groupby(s).size().to_numpy()

    tr, va = ~is_valid, is_valid
    X_tr, y_tr, g_tr = X[tr], labels[tr], group_sizes(tr)
    X_va, y_va, g_va = X[va], labels[va], group_sizes(va)

    train_set = lgb.Dataset(X_tr, label=y_tr, group=g_tr, feature_name=feature_names,
                            categorical_feature=cat_cols)
    valid_set = lgb.Dataset(X_va, label=y_va, group=g_va, reference=train_set)

    def feval(preds, dataset):
        return ("comp_ndcg@10",
                competition_ndcg10(dataset.get_label(), preds, g_va),
                True)

    params = {
        "objective": "lambdarank",
        "metric": "None",  # метрика своя: comp_ndcg@10 (см. feval)
        "label_gain": LABEL_GAIN,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "seed": args.seed,
        "verbosity": -1,
    }

    print("Обучение LightGBM (lambdarank) ...")
    booster = lgb.train(
        params, train_set, num_boost_round=args.num_boost_round,
        valid_sets=[valid_set], valid_names=["valid"], feval=feval,
        callbacks=[lgb.early_stopping(args.early_stopping, verbose=True),
                   lgb.log_evaluation(50)])

    best = booster.best_iteration
    valid_score = booster.best_score["valid"]["comp_ndcg@10"]
    print(f"Лучшая итерация: {best}; comp_ndcg@10 (valid) = {valid_score:.6f}")

    importance = sorted(zip(feature_names, booster.feature_importance().tolist()),
                        key=lambda kv: -kv[1])[:15]
    print("Топ признаков по числу сплитов:")
    for name, imp in importance:
        print(f"  {name}: {imp}")

    if best and best > 0:
        booster.save_model(args.out_model, num_iteration=best)
    else:
        booster.save_model(args.out_model)
    encoder.save("categorical_maps.json")

    artifacts = {
        "search_col": search_col,
        "item_col": item_col,
        "target_col": target_col,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "dropped_cols": dropped,
        "feature_names": feature_names,
        "use_item_id": not args.no_item_id,
        "group_feats": not args.no_group_feats,
        "target_to_label": {str(k): v for k, v in TARGET_TO_LABEL.items()},
        "label_gain": LABEL_GAIN,
        "best_iteration": int(best) if best else 0,
        "valid_comp_ndcg@10": float(valid_score),
        "train_file": args.train,
    }
    with open("artifacts.json", "w", encoding="utf-8") as f:
        json.dump(artifacts, f, ensure_ascii=False, indent=2)
    print(f"Сохранено: {args.out_model}, categorical_maps.json, artifacts.json")


if __name__ == "__main__":
    main()
