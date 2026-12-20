"""Признаки пары «запрос - кандидат». Все считаются из Snapshot, то есть до инференса."""
import numba as nb
import numpy as np

from .candidates import CHANNELS, Candidates
from .data import DAY, HOUR, Dataset
from .snapshot import NEVER, Snapshot

ITEM_NAMES = [
    "views_6h", "views_1d", "views_3d", "views_7d", "views_21d",
    "favorites_7d", "messages_1d", "messages_7d", "messages_21d",
]
REQUEST_NAMES = [
    "anchor_age_h", "seg_items", "seg_items_6h", "seg_items_1d", "seg_messages",
    "seg_last_message_h", "seg_favorites", "seg_span_h", "user_segments", "user_items",
]
OWN_NAMES = [
    "own", "own_views", "own_last_h", "own_first_h", "own_favorite", "own_items_after",
]
PLACE_NAMES = ["same_place", "place_share", "place_share_recent"]
# numba принимает глобальные числа, но не списки строк
N_REQUEST, N_OWN, N_PLACE = len(REQUEST_NAMES), len(OWN_NAMES), len(PLACE_NAMES)
FEATURES = (
    CHANNELS
    + ["cf_all_norm", "cf_message_norm", "knn_norm", "cf_all_rel", "cf_all_rank", "cf_norm_rank"]
    + OWN_NAMES
    + PLACE_NAMES
    + ITEM_NAMES
    + ["popularity", "popularity_rank", "item_age_h", "item_silence_h", "message_rate", "view_trend"]
    + ["anchor_views_7d", "anchor_messages_7d", "anchor_item_age_h"]
    + REQUEST_NAMES
    + ["group_views_1d", "group_message_rate", "microcat"]
)


@nb.njit(parallel=True)
def _request_features(
    segments, anchor_time, cutoff, seg_ptr, seg_user, pair_last, pair_first, pair_fav, pair_msg,
):
    out = np.zeros((len(segments), N_REQUEST), np.float32)
    n_seg = len(seg_user)
    for r in nb.prange(len(segments)):
        seg = segments[r]
        lo, hi = seg_ptr[seg], seg_ptr[seg + 1]
        last_message, first = NEVER, cutoff
        n_6h = n_1d = n_messages = n_favorites = 0
        for p in range(lo, hi):
            n_6h += pair_last[p] >= cutoff - 6 * HOUR
            n_1d += pair_last[p] >= cutoff - DAY
            n_messages += pair_msg[p] != NEVER
            n_favorites += pair_fav[p]
            last_message = max(last_message, pair_msg[p])
            first = min(first, pair_first[p])
        left, right = seg, seg + 1
        while left > 0 and seg_user[left - 1] == seg_user[seg]:
            left -= 1
        while right < n_seg and seg_user[right] == seg_user[seg]:
            right += 1
        out[r, 0] = (cutoff - anchor_time[r]) / HOUR
        out[r, 1], out[r, 2], out[r, 3], out[r, 4] = hi - lo, n_6h, n_1d, n_messages
        out[r, 5] = (cutoff - last_message) / HOUR if last_message != NEVER else np.nan
        out[r, 6] = n_favorites
        out[r, 7] = (cutoff - first) / HOUR
        out[r, 8], out[r, 9] = right - left, seg_ptr[right] - seg_ptr[left]
    return out


@nb.njit(parallel=True)
def _pair_features(
    ptr, item, own, score, score_norm, segments, anchors, cutoff,
    place, seg_ptr, pair_item, pair_first, pair_last, pair_views, pair_fav,
):
    own_out = np.full((len(item), N_OWN), np.nan, np.float32)
    place_out = np.zeros((len(item), N_PLACE), np.float32)
    ranks = np.empty((len(item), 3), np.float32)
    for r in nb.prange(len(segments)):
        lo, hi = seg_ptr[segments[r]], seg_ptr[segments[r] + 1]
        a, b = ptr[r], ptr[r + 1]
        # Доля интереса покупателя по локациям: всего и с упором на последние сутки.
        weights = 1.0 / (1.0 + (cutoff - pair_last[lo:hi]) / (24.0 * HOUR))
        total = weights.sum()
        share = nb.typed.Dict.empty(nb.int32, nb.float64)
        share_recent = nb.typed.Dict.empty(nb.int32, nb.float64)
        for p in range(lo, hi):
            key = place[pair_item[p]]
            share[key] = share.get(key, 0.0) + 1.0 / (hi - lo)
            share_recent[key] = share_recent.get(key, 0.0) + weights[p - lo] / total
        for k in range(a, b):
            key = place[item[k]]
            place_out[k, 0] = key == place[anchors[r]]
            place_out[k, 1] = share.get(key, 0.0)
            place_out[k, 2] = share_recent.get(key, 0.0)
            p = own[k]
            own_out[k, 0] = p >= 0
            if p >= 0:
                own_out[k, 1] = pair_views[p]
                own_out[k, 2] = (cutoff - pair_last[p]) / HOUR
                own_out[k, 3] = (cutoff - pair_first[p]) / HOUR
                own_out[k, 4] = pair_fav[p]
                own_out[k, 5] = hi - 1 - p
        if b > a:
            ranks[a:b, 0] = score[a:b] / max(score[a:b].max(), 1e-6)
            order = np.argsort(-score[a:b], kind="mergesort")
            order_norm = np.argsort(-score_norm[a:b], kind="mergesort")
            for k in range(b - a):
                ranks[a + order[k], 1] = k
                ranks[a + order_norm[k], 2] = k
    return own_out, place_out, ranks


class FeatureBuilder:
    """Держит статистики среза, общие для всех запросов, и считает матрицу признаков."""

    def __init__(self, data: Dataset, snap: Snapshot, popularity: np.ndarray):
        self.data, self.snap, self.popularity = data, snap, popularity
        # Место объявления по популярности внутри его локации.
        items = np.flatnonzero(data.active & (popularity > 0) & (data.place >= 0))
        items = items[np.lexsort((items, -popularity[items], data.place[items]))]
        starts = np.searchsorted(data.place[items], np.arange(data.place.max() + 1))
        self.popularity_rank = np.full(data.n_items, np.nan, np.float32)
        self.popularity_rank[items] = np.arange(len(items)) - starts[data.place[items]]

        known = data.group >= 0
        n_groups = data.group.max() + 1

        def per_group(name):
            values = snap.item_counts[known, ITEM_NAMES.index(name)]
            return np.bincount(data.group[known], values, n_groups).astype(np.float32)

        self.group_views = per_group("views_1d")
        self.group_message_rate = per_group("messages_7d") / (per_group("views_7d") + 100)

    def build(self, cand: Candidates, segments, anchors, anchor_time) -> np.ndarray:
        data, snap, item = self.data, self.snap, cand.item
        request = np.repeat(np.arange(len(segments)), np.diff(cand.ptr))
        counts = snap.item_counts[item]
        popularity = self.popularity[item]
        damp = np.sqrt(5.0 + popularity)
        cf_norm = cand.cf[:, 1] / damp
        own, place, ranks = _pair_features(
            cand.ptr, item, cand.own, cand.cf[:, 1].copy(), cf_norm, segments, anchors, snap.cutoff,
            data.place, snap.seg_ptr, snap.pair_item, snap.pair_first, snap.pair_last,
            snap.pair_views, snap.pair_fav,
        )
        per_request = _request_features(
            segments, anchor_time, snap.cutoff, snap.seg_ptr, snap.seg_user,
            snap.pair_last, snap.pair_first, snap.pair_fav, snap.pair_msg,
        )
        anchor_stats = np.column_stack([
            snap.item_counts[anchors, ITEM_NAMES.index("views_7d")],
            snap.item_counts[anchors, ITEM_NAMES.index("messages_7d")],
            (snap.cutoff - snap.item_first[anchors]) / HOUR,
        ]).astype(np.float32)
        group = data.group[item]
        views = {n: counts[:, ITEM_NAMES.index(n)] for n in ITEM_NAMES}
        age = (snap.cutoff - snap.item_first[item]) / HOUR
        matrix = np.column_stack([
            cand.cf, cf_norm, cand.cf[:, 2] / damp, cand.cf[:, CHANNELS.index("knn_view")] / damp, ranks,
            own,
            place, counts,
            popularity, self.popularity_rank[item],
            age,
            (snap.cutoff - snap.item_last[item]) / HOUR,
            views["messages_21d"] / (views["views_21d"] + 20),
            views["views_1d"] / (views["views_7d"] / 7 + 1),
            anchor_stats[request], per_request[request],
            self.group_views[group], self.group_message_rate[group], data.microcat[item],
        ]).astype(np.float32)
        assert matrix.shape[1] == len(FEATURES)
        return matrix
