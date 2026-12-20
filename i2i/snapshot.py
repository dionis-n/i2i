"""Срез истории на момент отсечения: всё, что система знает перед инференсом.

Любая статистика строится только из событий с t < cutoff, поэтому утечки из будущего нет
по построению, а одни и те же функции работают и на валидации, и на тесте.
"""
from dataclasses import dataclass

import numba as nb
import numpy as np

from .data import DAY, FAVORITE, HOUR, MESSAGE, VIEW, Dataset, unpack

NEVER = -(2**30)  # «события не было»
ANCHOR_WINDOW = 6 * HOUR  # запрос возникает, если объявление смотрели в последние 6 часов
TARGET_WINDOW = 24 * HOUR

# Статистика объявления: (тип события, окно в секундах)
ITEM_COUNTERS = [
    (VIEW, 6 * HOUR),
    (VIEW, DAY),
    (VIEW, 3 * DAY),
    (VIEW, 7 * DAY),
    (VIEW, 21 * DAY),
    (FAVORITE, 7 * DAY),
    (MESSAGE, DAY),
    (MESSAGE, 7 * DAY),
    (MESSAGE, 21 * DAY),
]


@dataclass
class Snapshot:
    """Пары «покупатель - объявление», сгруппированные в сегменты.

    Сегмент - это интерес одного покупателя в одной группе (микрокатегория x регион);
    внутри сегмента пары идут по времени последнего действия.
    """

    cutoff: int
    seg_ptr: np.ndarray  # пары сегмента s: [seg_ptr[s], seg_ptr[s + 1])
    seg_user: np.ndarray
    seg_group: np.ndarray
    pair_seg: np.ndarray
    pair_item: np.ndarray
    pair_first: np.ndarray  # время первого действия
    pair_last: np.ndarray  # время последнего действия
    pair_views: np.ndarray
    pair_fav: np.ndarray
    pair_msg: np.ndarray  # время первого сообщения или NEVER
    item_ptr: np.ndarray  # обратный индекс: объявление -> его пары, свежие первыми
    item_pairs: np.ndarray
    item_counts: np.ndarray  # [объявление, счётчик из ITEM_COUNTERS]
    item_first: np.ndarray  # первое и последнее появление объявления в логе
    item_last: np.ndarray


@nb.njit(parallel=True)
def _count_pairs(user_ptr, events, group, cutoff):
    n_users = len(user_ptr) - 1
    counts = np.zeros(n_users + 1, np.int64)
    for u in nb.prange(n_users):
        previous, n = -1, 0
        for e in range(user_ptr[u], user_ptr[u + 1]):
            item, t, _ = unpack(events[e])
            if t < cutoff and group[item] >= 0 and item != previous:
                previous = item
                n += 1
        counts[u + 1] = n
    return counts


@nb.njit(parallel=True)
def _fill_pairs(user_ptr, events, group, cutoff, out_ptr, item, first, last, views, fav, msg):
    for u in nb.prange(len(user_ptr) - 1):
        lo, hi = out_ptr[u], out_ptr[u + 1]
        if lo == hi:
            continue
        previous, p = -1, lo - 1
        for e in range(user_ptr[u], user_ptr[u + 1]):
            i, t, kind = unpack(events[e])
            if t >= cutoff or group[i] < 0:
                continue
            if i != previous:
                previous = i
                p += 1
                item[p], first[p], views[p], fav[p], msg[p] = i, t, 0, False, NEVER
            last[p] = t
            if kind == VIEW:
                views[p] = min(views[p] + 1, 1000)
            elif kind == FAVORITE:
                fav[p] = True
            elif msg[p] == NEVER:
                msg[p] = t
        # Порядок (группа, время последнего действия); при равенстве - по объявлению.
        key = np.empty(hi - lo, np.int64)
        for k in range(hi - lo):
            key[k] = (np.int64(group[item[lo + k]]) << 32) | (last[lo + k] + 2**30)
        order = np.argsort(key, kind="mergesort") + lo
        # Без цикла по кортежу массивов: внутри prange numba молча его пропускает.
        item[lo:hi] = item[order]
        first[lo:hi] = first[order]
        last[lo:hi] = last[order]
        msg[lo:hi] = msg[order]
        views[lo:hi] = views[order]
        fav[lo:hi] = fav[order]


@nb.njit
def _segments(out_ptr, pair_item, group):
    """Границы сегментов «покупатель x группа»."""
    n_pairs = len(pair_item)
    pair_seg = np.empty(n_pairs, np.int32)
    n_seg = -1
    for u in range(len(out_ptr) - 1):
        previous = -1
        for p in range(out_ptr[u], out_ptr[u + 1]):
            g = group[pair_item[p]]
            if g != previous:
                previous = g
                n_seg += 1
            pair_seg[p] = n_seg
    n_seg += 1
    seg_ptr = np.zeros(n_seg + 1, np.int64)
    seg_user = np.empty(n_seg, np.int32)
    seg_group = np.empty(n_seg, np.int32)
    for u in range(len(out_ptr) - 1):
        for p in range(out_ptr[u], out_ptr[u + 1]):
            s = pair_seg[p]
            seg_ptr[s + 1] = p + 1
            seg_user[s] = u
            seg_group[s] = group[pair_item[p]]
    return pair_seg, seg_ptr, seg_user, seg_group


@nb.njit(parallel=True)
def _invert(pair_item, pair_last, n_items):
    ptr = np.zeros(n_items + 1, np.int64)
    for i in pair_item:
        ptr[i + 1] += 1
    ptr = np.cumsum(ptr)
    cursor = ptr[:-1].copy()
    pairs = np.empty(len(pair_item), np.int32)
    for p in range(len(pair_item)):
        i = pair_item[p]
        pairs[cursor[i]] = p
        cursor[i] += 1
    for i in nb.prange(n_items):
        segment = pairs[ptr[i] : ptr[i + 1]]
        if len(segment) > 1:
            segment[:] = segment[np.argsort(-pair_last[segment], kind="mergesort")]
    return ptr, pairs


@nb.njit
def _item_stats(events, cutoff, n_items, kinds, windows):
    counts = np.zeros((n_items, len(kinds)), np.float32)
    first = np.full(n_items, 2**30, np.int32)
    last = np.full(n_items, NEVER, np.int32)
    for event in events:
        item, t, kind = unpack(event)
        if t >= cutoff:
            continue
        first[item] = min(first[item], t)
        last[item] = max(last[item], t)
        for c in range(len(kinds)):
            if kind == kinds[c] and t >= cutoff - windows[c]:
                counts[item, c] += 1
    return counts, first, last


def build_snapshot(data: Dataset, cutoff: int) -> Snapshot:
    out_ptr = np.cumsum(_count_pairs(data.user_ptr, data.events, data.group, cutoff))
    n = out_ptr[-1]
    item, first, last, msg = (np.empty(n, np.int32) for _ in range(4))
    views, fav = np.empty(n, np.int16), np.empty(n, np.bool_)
    _fill_pairs(
        data.user_ptr, data.events, data.group, cutoff, out_ptr, item, first, last, views, fav, msg
    )
    pair_seg, seg_ptr, seg_user, seg_group = _segments(out_ptr, item, data.group)
    item_ptr, item_pairs = _invert(item, last, data.n_items)
    kinds, windows = (np.array(x) for x in zip(*ITEM_COUNTERS))
    counts, item_first, item_last = _item_stats(data.events, cutoff, data.n_items, kinds, windows)
    return Snapshot(
        cutoff, seg_ptr, seg_user, seg_group, pair_seg, item, first, last, views, fav, msg,
        item_ptr, item_pairs, counts, item_first, item_last,
    )


@nb.njit
def _find_segments(seg_user, seg_group, user, group):
    """Сегменты упорядочены по (user, group) - ищем двоичным поиском."""
    out = np.empty(len(user), np.int64)
    for r in range(len(user)):
        lo, hi = 0, len(seg_user)
        while lo < hi:
            mid = (lo + hi) // 2
            if (seg_user[mid], seg_group[mid]) < (user[r], group[r]):
                lo = mid + 1
            else:
                hi = mid
        out[r] = lo
    return out


def request_segments(data: Dataset, snap: Snapshot, user, anchor) -> np.ndarray:
    segments = _find_segments(snap.seg_user, snap.seg_group, user, data.group[anchor])
    assert (snap.seg_user[segments] == user).all()
    assert (snap.seg_group[segments] == data.group[anchor]).all()
    return segments


@nb.njit
def _simulate(user_ptr, events, active, group, cutoff, window):
    """Последний просмотренный за окно активный айтем каждого сегмента."""
    users, anchors, times = [], [], []
    for u in range(len(user_ptr) - 1):
        best = {}
        for e in range(user_ptr[u], user_ptr[u + 1]):
            item, t, kind = unpack(events[e])
            if kind != VIEW or t >= cutoff or t < cutoff - window:
                continue
            g = group[item]
            if g < 0 or not active[item]:
                continue
            if g not in best or t > best[g][1]:
                best[g] = (item, t)
        for g in best:
            users.append(u)
            anchors.append(best[g][0])
            times.append(best[g][1])
    return np.array(users), np.array(anchors), np.array(times)


def simulate_requests(data: Dataset, snap: Snapshot):
    """Воспроизводит правило, по которому собран requests.parquet.

    Одна строка на тройку (покупатель, микрокатегория, регион); опорное объявление -
    последнее просмотренное за 6 часов до отсечения.
    """
    return _simulate(
        data.user_ptr, data.events, data.active, data.group, snap.cutoff, ANCHOR_WINDOW
    )


@nb.njit
def _targets(user_ptr, events, active, group, cutoff, window, user, anchor):
    ptr = np.zeros(len(user) + 1, np.int64)
    items = []
    for r in range(len(user)):
        g = group[anchor[r]]
        previous = -1  # объявление, первое сообщение по которому уже учтено
        for e in range(user_ptr[user[r]], user_ptr[user[r] + 1]):
            item, t, kind = unpack(events[e])
            if kind != MESSAGE or item == previous:
                continue
            previous = item
            fresh = cutoff <= t < cutoff + window
            if fresh and group[item] == g and active[item] and item != anchor[r]:
                items.append(item)
        ptr[r + 1] = len(items)
    return ptr, np.array(items)


def request_targets(data: Dataset, cutoff: int, user, anchor):
    """Релевантные объявления: первое сообщение продавцу за 24 часа после отсечения."""
    return _targets(
        data.user_ptr, data.events, data.active, data.group, cutoff, TARGET_WINDOW, user, anchor
    )
