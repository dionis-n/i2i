"""Загрузка parquet-файлов и перевод их в компактные numpy-массивы.

Объявления и покупатели получают плотные индексы 0..N-1, время переводится в секунды
относительно сбора датасета (0 = момент отсечения теста, прошлое отрицательное).

103 млн событий должны помещаться в память обычного ноутбука, поэтому каждое событие
упаковано в одно число int64: [объявление | время | тип]. Сортировка таких чисел внутри
покупателя сразу даёт порядок (объявление, время, тип).
"""
from dataclasses import dataclass
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl
import pyarrow.parquet as pq

HOUR = 3600
DAY = 24 * HOUR
VIEW, FAVORITE, MESSAGE = 0, 1, 2
EVENT_CODES = {"view": VIEW, "favorite": FAVORITE, "first_text_message": MESSAGE}

KIND_BITS = 2
TIME_BITS = 22  # 28 суток = 2.42 млн секунд < 2**22
TIME_ORIGIN = 28 * DAY + 1  # сдвиг, чтобы упакованное время было неотрицательным


@dataclass
class Dataset:
    user_ptr: np.ndarray  # события покупателя u: events[user_ptr[u]:user_ptr[u + 1]]
    events: np.ndarray  # int64, упакованные события
    user_ids: np.ndarray  # индекс -> исходный user_id
    item_ids: np.ndarray  # индекс -> исходный item_id
    active: np.ndarray  # bool, есть ли объявление в каталоге
    microcat: np.ndarray  # int16
    group: np.ndarray  # int32, микрокатегория x регион; -1, если регион неизвестен
    place: np.ndarray  # int32, микрокатегория x локация; -1, если локация неизвестна

    @property
    def n_items(self) -> int:
        return len(self.item_ids)


@nb.njit(inline="always")
def unpack(event):
    """Упакованное событие -> (объявление, секунды, тип)."""
    kind = event & ((1 << KIND_BITS) - 1)
    t = ((event >> KIND_BITS) & ((1 << TIME_BITS) - 1)) - TIME_ORIGIN
    return event >> (KIND_BITS + TIME_BITS), t, kind


def pack(item, t, kind):
    return (
        (item.astype(np.int64) << (KIND_BITS + TIME_BITS))
        | ((t.astype(np.int64) + TIME_ORIGIN) << KIND_BITS)
        | kind
    )


@nb.njit
def _scatter(user, event, cursor, out):
    """Раскладывает порцию событий по покупателям (сортировка подсчётом)."""
    for i in range(len(user)):
        out[cursor[user[i]]] = event[i]
        cursor[user[i]] += 1


@nb.njit(parallel=True)
def _sort_segments(ptr, values):
    for s in nb.prange(len(ptr) - 1):
        values[ptr[s] : ptr[s + 1]].sort()


def _codes(values: pl.Series) -> np.ndarray:
    """Плотные коды 0..K-1 в порядке возрастания исходного id; пропуск -> -1."""
    return values.rank("dense").cast(pl.Int32).fill_null(0).to_numpy() - 1


def _load_items(data_dir: Path) -> pl.DataFrame:
    """Атрибуты активных объявлений берём из каталога - по нему фильтруется выдача.

    Снятые с публикации берём из истории: в выдачу они не попадают, но говорят об интересе.
    """
    attrs = ["microcat_id", "location_id", "region_id"]
    catalog = pl.scan_parquet(data_dir / "catalog.parquet").with_columns(active=pl.lit(True))
    return (
        pl.scan_parquet(data_dir / "history.parquet")
        .group_by("item_id")
        .agg(pl.col(attrs).max())
        .join(catalog, on="item_id", how="left", suffix="_cat")
        .with_columns(pl.col("active").fill_null(False))
        .select(
            "item_id",
            "active",
            *[
                pl.when("active").then(pl.col(f"{a}_cat")).otherwise(pl.col(a)).alias(a)
                for a in attrs
            ],
        )
        .sort("item_id")
        .collect(engine="streaming")
    )


def load_dataset(data_dir: Path) -> Dataset:
    items = _load_items(data_dir)
    item_ids = items["item_id"].to_numpy()
    microcat, location, region = (
        _codes(items[a]) for a in ("microcat_id", "location_id", "region_id")
    )

    def cross(other):
        return np.where(other >= 0, microcat * (other.max() + 1) + other, -1).astype(np.int32)

    history = data_dir / "history.parquet"
    per_user = (
        pl.scan_parquet(history).group_by("user_id").len().sort("user_id").collect(engine="streaming")
    )
    user_ids = per_user["user_id"].to_numpy()
    user_ptr = np.concatenate([[0], np.cumsum(per_user["len"].to_numpy(), dtype=np.int64)])

    events = np.empty(user_ptr[-1], np.int64)
    cursor = user_ptr[:-1].copy()
    columns = ["user_id", "item_id", "event_type", "event_time_offset_us"]
    for batch in pq.ParquetFile(history).iter_batches(4_000_000, columns=columns):
        part = pl.from_arrow(batch)
        kind = part["event_type"].replace_strict(EVENT_CODES, return_dtype=pl.Int64).to_numpy()
        t = part["event_time_offset_us"].to_numpy() // 1_000_000
        item = np.searchsorted(item_ids, part["item_id"].to_numpy())
        user = np.searchsorted(user_ids, part["user_id"].to_numpy())
        _scatter(user, pack(item, t, kind), cursor, events)
    _sort_segments(user_ptr, events)

    return Dataset(
        user_ptr=user_ptr,
        events=events,
        user_ids=user_ids,
        item_ids=item_ids,
        active=items["active"].to_numpy().copy(),
        microcat=microcat.astype(np.int16),
        group=cross(region),
        place=cross(location),
    )


def load_cached(data_dir: Path, cache_dir: Path) -> Dataset:
    """Разбор parquet небыстрый, поэтому готовые массивы хранятся рядом в .npy."""
    fields = list(Dataset.__dataclass_fields__)
    done = cache_dir / "done"
    if done.exists():
        return Dataset(**{f: np.load(cache_dir / f"{f}.npy") for f in fields})
    dataset = load_dataset(data_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for f in fields:
        np.save(cache_dir / f"{f}.npy", getattr(dataset, f))
    done.touch()
    return dataset
