"""Кандидатогенерация: для каждого запроса собирает до пары сотен объявлений из трёх источников.

1. i2i по совместным действиям: кто смотрел опорное (и другие недавние объявления покупателя
   в этой же группе), смотрел рядом по времени и вот это.
2. Личная история: уже открытые объявления группы, по которым покупатель ещё не писал.
3. Популярное сейчас в той же микрокатегории и локации / регионе - для редких опорных.
"""
from dataclasses import dataclass

import numba as nb
import numpy as np

from .data import HOUR, Dataset, unpack
from .snapshot import NEVER, Snapshot

MAX_SEEDS = 40  # сколько последних объявлений покупателя служат опорой
MAX_VIEWERS = 400  # сколько последних зрителей опорного просматриваем
MAX_STEPS = 40  # сколько соседних действий зрителя берём в каждую сторону
MAX_NEIGHBOR_ITEMS = 100  # сколько последних объявлений похожего покупателя учитываем
MAX_SLOTS = 1 << 17  # верхняя граница числа различных соседей на запрос
TOP_I2I = 300
TOP_OWN = 60
TOP_POPULAR = 30  # размер списка популярного на локацию и на регион

# Каналы совместности, накапливаемые для каждого кандидата
CHANNELS = [
    "cf_anchor",  # близость к опорному объявлению
    "cf_all",  # близость ко всем недавним объявлениям покупателя в группе
    "cf_message",  # зрители опорного написали по кандидату
    "cf_favorite",  # ... добавили кандидата в избранное
    "cf_seeds",  # со сколькими разными опорами связан кандидат
    "cf_session",  # просмотрено в пределах 30 минут от опоры
    "cf_after",  # просмотрено после опоры, а не до неё
    "cf_recent",  # совместные просмотры последних дней весят больше старых
    "knn_view",  # похожие покупатели (2+ общих объявления) смотрели кандидата
    "knn_message",  # ... написали по нему
]
N_CHANNELS = len(CHANNELS)

@dataclass
class Candidates:
    ptr: np.ndarray  # кандидаты запроса r: [ptr[r], ptr[r + 1])
    item: np.ndarray
    cf: np.ndarray  # [кандидат, канал]
    own: np.ndarray  # индекс пары покупатель-кандидат в Snapshot или -1


@nb.njit
def _popularity(events, cutoff, n_items, tau, kind_weights):
    score = np.zeros(n_items, np.float32)
    for event in events:
        item, t, kind = unpack(event)
        if t < cutoff:
            score[item] += kind_weights[kind] * np.exp((t - cutoff) / tau)
    return score


def _top_by_key(key, score, active, top):
    """CSR «ключ -> top лучших активных объявлений по убыванию score»."""
    items = np.flatnonzero(active & (key >= 0) & (score > 0))
    items = items[np.lexsort((items, -score[items], key[items]))]
    starts = np.searchsorted(key[items], np.arange(key.max() + 2))
    rank = np.arange(len(items)) - starts[key[items]]
    items = items[rank < top]
    return np.searchsorted(key[items], np.arange(key.max() + 2)), items.astype(np.int32)


def popular_lists(data: Dataset, snap: Snapshot):
    """Просмотры и обращения с экспоненциальным забыванием: сегодняшнее важнее недельного."""
    weights = np.array([1.0, 3.0, 10.0])
    score = _popularity(data.events, snap.cutoff, data.n_items, 24.0 * HOUR, weights)
    return (
        _top_by_key(data.place, score, data.active, TOP_POPULAR),
        _top_by_key(data.group, score, data.active, TOP_POPULAR),
        score,
    )


@nb.njit(parallel=True)
def _retrieve(
    segments, anchors, cutoff, active, place, popularity,
    seg_ptr, pair_seg, pair_item, pair_last, pair_fav, pair_msg, item_ptr, item_pairs,
    place_ptr, place_items, group_ptr, group_items, seg_group,
):
    n_requests, n_threads = len(segments), nb.get_num_threads()
    width = TOP_I2I + TOP_OWN + 2 * TOP_POPULAR
    out_count = np.zeros(n_requests, np.int64)
    out_item = np.empty((n_requests, width), np.int32)
    out_own = np.empty((n_requests, width), np.int32)
    out_cf = np.empty((n_requests, width, N_CHANNELS), np.float32)

    for thread in nb.prange(n_threads):
        slot_of = np.full(len(active), -1, np.int32)  # объявление -> строка в scores
        slots = np.empty(MAX_SLOTS, np.int32)
        scores = np.zeros((MAX_SLOTS, N_CHANNELS), np.float32)
        last_seed = np.empty(MAX_SLOTS, np.int32)
        own_pair = np.empty(MAX_SLOTS, np.int32)
        neighbor = np.empty(MAX_SEEDS * MAX_VIEWERS, np.int32)
        neighbor_weight = np.empty(MAX_SEEDS * MAX_VIEWERS, np.float32)

        for r in range(thread, n_requests, n_threads):
            seg, anchor, n = segments[r], anchors[r], 0
            begin, end = seg_ptr[seg], seg_ptr[seg + 1]

            # Личная история получает первые строки, чтобы её не вытеснил лимит MAX_SLOTS.
            n_own = 0
            for p in range(end - 1, begin - 1, -1):
                item = pair_item[p]
                if item == anchor or not active[item] or pair_msg[p] != NEVER or n_own == TOP_OWN:
                    continue
                slot_of[item], slots[n], own_pair[n], last_seed[n] = n, item, p, -1
                scores[n] = 0
                n += 1
                n_own += 1

            n_neighbors = 0
            for p in range(end - 1, max(begin, end - MAX_SEEDS) - 1, -1):
                seed = pair_item[p]
                is_anchor = seed == anchor
                # Вклад опорного падает с его давностью в днях; написал/добавил - интерес сильнее.
                seed_weight = 1.0 / (1.0 + (cutoff - pair_last[p]) / (24.0 * HOUR))
                if pair_msg[p] != NEVER or pair_fav[p]:
                    seed_weight *= 2.0
                first = item_ptr[seed]
                n_viewers = min(item_ptr[seed + 1] - first, MAX_VIEWERS)
                for q in range(first, first + n_viewers):
                    viewer = item_pairs[q]
                    other = pair_seg[viewer]
                    if other == seg:
                        continue
                    # Популярная опора - слабое свидетельство похожести двух покупателей.
                    neighbor[n_neighbors] = other
                    neighbor_weight[n_neighbors] = seed_weight / np.log2(
                        2.0 + item_ptr[seed + 1] - first
                    )
                    n_neighbors += 1
                    lo, hi = seg_ptr[other], seg_ptr[other + 1]
                    # Человек, листавший сотни объявлений, говорит о каждом меньше.
                    user_weight = 1.0 / np.log2(2.0 + hi - lo)
                    recency = np.exp((pair_last[viewer] - cutoff) / (72.0 * HOUR))
                    for k in range(max(lo, viewer - MAX_STEPS), min(hi, viewer + MAX_STEPS + 1)):
                        item = pair_item[k]
                        if k == viewer or item == anchor or not active[item]:
                            continue
                        slot = slot_of[item]
                        if slot < 0:
                            if n == MAX_SLOTS:
                                continue
                            slot = n
                            slot_of[item], slots[n], own_pair[n], last_seed[n] = n, item, -1, -1
                            scores[n] = 0
                            n += 1
                        gap = abs(pair_last[k] - pair_last[viewer])
                        weight = user_weight / (1.0 + gap / (6.0 * HOUR))
                        if is_anchor:
                            scores[slot, 0] += weight
                        scores[slot, 1] += weight * seed_weight
                        if gap <= HOUR // 2:
                            scores[slot, 5] += user_weight * seed_weight
                        if k > viewer:
                            scores[slot, 6] += weight * seed_weight
                        scores[slot, 7] += weight * seed_weight * recency
                        if pair_msg[k] != NEVER:
                            scores[slot, 2] += user_weight * seed_weight
                        if pair_fav[k]:
                            scores[slot, 3] += user_weight * seed_weight
                        if last_seed[slot] != p:
                            last_seed[slot] = p
                            scores[slot, 4] += 1

            # Похожие покупатели: пересеклись с нашим минимум по двум объявлениям.
            order = np.argsort(neighbor[:n_neighbors], kind="mergesort")
            k = 0
            while k < n_neighbors:
                other, overlap, n_common = neighbor[order[k]], 0.0, 0
                while k < n_neighbors and neighbor[order[k]] == other:
                    overlap += neighbor_weight[order[k]]
                    n_common += 1
                    k += 1
                if n_common < 2:
                    continue
                lo, hi = seg_ptr[other], seg_ptr[other + 1]
                similarity = overlap * n_common / np.sqrt(float(hi - lo))
                for q in range(max(lo, hi - MAX_NEIGHBOR_ITEMS), hi):
                    item = pair_item[q]
                    if item == anchor or not active[item]:
                        continue
                    slot = slot_of[item]
                    if slot < 0:
                        if n == MAX_SLOTS:
                            continue
                        slot = n
                        slot_of[item], slots[n], own_pair[n], last_seed[n] = n, item, -1, -1
                        scores[n] = 0
                        n += 1
                    scores[slot, 8] += similarity
                    if pair_msg[q] != NEVER:
                        scores[slot, 9] += similarity

            # Уже написанные продавцам объявления рекомендовать нельзя.
            for p in range(begin, end):
                slot = slot_of[pair_item[p]]
                if slot >= 0 and pair_msg[p] != NEVER:
                    scores[slot] = 0

            n_out = n_own
            for k in range(n_own):
                out_item[r, k], out_own[r, k] = slots[k], own_pair[k]
                out_cf[r, k] = scores[k]
            if n > n_own:
                # Мягкий штраф за популярность не даёт хитам забить выдачу.
                rank_score = np.empty(n - n_own, np.float32)
                for k in range(n_own, n):
                    evidence = scores[k, 1] + scores[k, 8] + 3 * (scores[k, 2] + scores[k, 9])
                    rank_score[k - n_own] = evidence / (5.0 + popularity[slots[k]]) ** 0.25
                order = np.argsort(-rank_score, kind="mergesort")
                for k in order[:TOP_I2I]:
                    if rank_score[k] <= 0:
                        break
                    slot = k + n_own
                    out_item[r, n_out], out_own[r, n_out] = slots[slot], -1
                    out_cf[r, n_out] = scores[slot]
                    n_out += 1

            # Отметки: -1 «не встречалось», -2 «уже в ответе», -3 «запрещено».
            for k in range(n_out):
                slot_of[out_item[r, k]] = -2
            for p in range(begin, end):
                if slot_of[pair_item[p]] != -2:
                    slot_of[pair_item[p]] = -3
            slot_of[anchor] = -3
            key = place[anchor]
            group = seg_group[seg]
            for source in range(2):
                if source == 0:
                    chosen = place_items[place_ptr[key] : place_ptr[key + 1]]
                else:
                    chosen = group_items[group_ptr[group] : group_ptr[group + 1]]
                for item in chosen:
                    state = slot_of[item]
                    if state <= -2:
                        continue
                    out_item[r, n_out], out_own[r, n_out] = item, -1
                    out_cf[r, n_out] = scores[state] if state >= 0 else np.zeros(
                        N_CHANNELS, np.float32
                    )
                    slot_of[item] = -2
                    n_out += 1
            out_count[r] = n_out

            for k in range(n):
                slot_of[slots[k]] = -1
            for k in range(n_out):
                slot_of[out_item[r, k]] = -1
            for p in range(begin, end):
                slot_of[pair_item[p]] = -1
            slot_of[anchor] = -1

    return out_count, out_item, out_own, out_cf


def retrieve(data: Dataset, snap: Snapshot, popular, segments, anchors) -> Candidates:
    (place_ptr, place_items), (group_ptr, group_items), popularity = popular
    count, item, own, cf = _retrieve(
        segments, anchors, snap.cutoff, data.active, data.place, popularity,
        snap.seg_ptr, snap.pair_seg, snap.pair_item, snap.pair_last, snap.pair_fav,
        snap.pair_msg, snap.item_ptr, snap.item_pairs, place_ptr, place_items, group_ptr, group_items,
        snap.seg_group,
    )
    filled = np.arange(item.shape[1]) < count[:, None]
    return Candidates(np.concatenate([[0], np.cumsum(count)]), item[filled], cf[filled], own[filled])
