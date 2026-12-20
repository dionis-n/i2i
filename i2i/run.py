"""Точка входа.

python -m i2i.run validate   # обучение на прошлых днях, метрики на последних сутках истории
python -m i2i.run predict    # обучение на всех днях, answer.csv и answer_extra.csv
"""
import argparse
import gc
import json
import time
from pathlib import Path

import catboost as cb
import numpy as np
import polars as pl

from .candidates import popular_lists, retrieve
from .data import DAY, Dataset, load_cached
from .features import FEATURES, FeatureBuilder
from .metrics import ndcg_at_k, recall_at_k
from .snapshot import build_snapshot, request_segments, request_targets, simulate_requests

TOP_K = 10
TRAIN_DAYS = 5  # сколько прошлых суток служат обучающими примерами
NEGATIVE_SHARE = 0.35  # доля оставляемых нерелевантных кандидатов в обучении
BATCH = 10_000  # запросов в одной порции инференса
PARAMS = dict(
    loss_function="Logloss",  # вероятность «напишет продавцу»; ранжирующие функции прироста не дали
    iterations=1000,
    learning_rate=0.15,
    depth=6,
    border_count=128,
    random_seed=1,
    thread_count=8,  # зафиксировано вместе с обучением на CPU ради повторяемости ответа
    verbose=False,
    allow_writing_files=False,
)


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


class Recommender:
    """Срез истории на момент отсечения + всё, что из него предрассчитано."""

    def __init__(self, data: Dataset, cutoff: int):
        self.data = data
        self.snap = build_snapshot(data, cutoff)
        self.popular = popular_lists(data, self.snap)
        self.features = FeatureBuilder(data, self.snap, self.popular[2])

    def candidates(self, user, anchor, anchor_time):
        segments = request_segments(self.data, self.snap, user, anchor)
        cand = retrieve(self.data, self.snap, self.popular, segments, anchor)
        return cand, self.features.build(cand, segments, anchor, anchor_time)


def labelled_day(data: Dataset, days_ago: int):
    """Запросы, кандидаты и ответы, как если бы датасет собрали days_ago суток назад."""
    cutoff = -DAY * days_ago
    recommender = Recommender(data, cutoff)
    user, anchor, anchor_time = simulate_requests(data, recommender.snap)
    ptr, targets = request_targets(data, cutoff, user, anchor)
    # На запросах без релевантных объявлений метрика не определена, учиться там нечему.
    keep = np.flatnonzero(np.diff(ptr) > 0)
    relevant = [set(targets[ptr[r] : ptr[r + 1]].tolist()) for r in keep]
    cand, matrix = recommender.candidates(user[keep], anchor[keep], anchor_time[keep])
    return recommender, cand, matrix, relevant


def labels(cand, relevant):
    out = np.zeros(len(cand.item), np.int8)
    for r, items in enumerate(relevant):
        part = slice(cand.ptr[r], cand.ptr[r + 1])
        out[part] = np.isin(cand.item[part], list(items))
    return out


def train(data: Dataset, days) -> cb.CatBoost:
    parts = []
    for day in days:
        _, cand, matrix, relevant = labelled_day(data, day)
        y = labels(cand, relevant)
        keep = (y > 0) | (np.random.default_rng(day).random(len(y)) < NEGATIVE_SHARE)
        parts.append((matrix[keep], y[keep]))
        log(f"день -{day}: запросов {len(relevant)}, строк {keep.sum()}, релевантных {y.sum()}")
        del cand, matrix
        gc.collect()
    matrix, y = (np.concatenate(x) for x in zip(*parts))
    return cb.CatBoost(PARAMS).fit(cb.Pool(matrix, y, feature_names=FEATURES))


def rank(cand, score):
    """Индексы объявлений каждого запроса по убыванию score (ничьи - по индексу)."""
    request = np.repeat(np.arange(len(cand.ptr) - 1), np.diff(cand.ptr))
    ordered = cand.item[np.lexsort((cand.item, -score, request))]
    return [ordered[a:b] for a, b in zip(cand.ptr[:-1], cand.ptr[1:])]


def validate(data: Dataset, holdout: int, out: Path):
    """Обучение строго на днях до отложенного, метрики - на отложенном."""
    model = train(data, range(holdout + 1, holdout + 1 + TRAIN_DAYS))
    recommender, cand, matrix, relevant = labelled_day(data, holdout)
    seen = recommender.snap.item_first < 2**30
    rankings = {
        "совместные просмотры, без модели": rank(cand, matrix[:, FEATURES.index("cf_all")]),
        "популярное, без модели": rank(cand, matrix[:, FEATURES.index("popularity")]),
        "порядок кандидатогенерации": [
            cand.item[a:b] for a, b in zip(cand.ptr[:-1], cand.ptr[1:])
        ],
        "CatBoost": rank(cand, model.predict(matrix)),
    }
    report = {"запросов": len(relevant), "кандидатов на запрос": float(np.diff(cand.ptr).mean())}
    for name, ranking in rankings.items():
        report[name] = {
            "NDCG@10": float(np.mean([ndcg_at_k(x, y) for x, y in zip(ranking, relevant)])),
            "Recall@100": float(np.mean([recall_at_k(x, y) for x, y in zip(ranking, relevant)])),
        }
    report["Recall всех кандидатов"] = float(
        np.mean([recall_at_k(x, y, None) for x, y in zip(rankings["CatBoost"], relevant)])
    )
    weights = sorted(zip(model.get_feature_importance(), FEATURES), reverse=True)
    report["топ-10 признаков"] = [name for _, name in weights[:10]]
    report["потолок Recall: объявление уже встречалось в логе"] = float(
        np.mean([np.mean([seen[i] for i in y]) for y in relevant])
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (out / f"validation_day{holdout}.json").write_text(text + "\n", encoding="utf-8")
    log(text)


def recommend(recommender: Recommender, model: cb.CatBoost, requests: pl.DataFrame):
    data = recommender.data
    user = np.searchsorted(data.user_ids, requests["user_id"].to_numpy())
    anchor = np.searchsorted(data.item_ids, requests["anchor_item_id"].to_numpy())
    anchor_time = requests["anchor_view_offset_us"].to_numpy() // 1_000_000
    answers = []
    for start in range(0, len(user), BATCH):
        part = slice(start, start + BATCH)
        cand, matrix = recommender.candidates(user[part], anchor[part], anchor_time[part])
        for items in rank(cand, model.predict(matrix)):
            answers.append(" ".join(map(str, data.item_ids[items[:TOP_K]])))
        log(f"ответов готово: {len(answers)} из {len(user)}")
    return pl.DataFrame({"request_id": requests["request_id"], "item_ids": answers})


def predict(data: Dataset, data_dir: Path, out: Path):
    model = train(data, range(1, 1 + TRAIN_DAYS))
    model.save_model(out / "model.cbm")
    recommender = Recommender(data, 0)
    # Маленький файл для автопроверки считается первым, полный занимает около получаса.
    for source, target in (("requests", "answer"), ("requests_extra", "answer_extra")):
        requests = pl.read_parquet(data_dir / f"{source}.parquet")
        recommend(recommender, model, requests).write_csv(out / f"{target}.csv")
        log(f"записан {target}.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "predict"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--holdout", type=int, default=1, help="какие сутки назад отложить")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_cached(args.data, Path("artifacts/cache"))
    log(f"данные загружены: событий {len(data.events)}, объявлений {data.n_items}")
    if args.command == "validate":
        validate(data, args.holdout, args.out)
    else:
        predict(data, args.data, args.out)


if __name__ == "__main__":
    main()
