"""Проверки на маленьком синтетическом датасете: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

from i2i.data import DAY, HOUR, MESSAGE, VIEW, Dataset, pack, unpack  # noqa: E402
from i2i.metrics import ndcg_at_k, recall_at_k  # noqa: E402
from i2i.run import Recommender  # noqa: E402
from i2i.snapshot import build_snapshot, request_targets, simulate_requests  # noqa: E402

N_USERS, N_ITEMS, PER_USER = 300, 120, 30


def make_dataset(events_per_user, n_items=N_ITEMS):
    """events_per_user: список массивов (item, t, kind)."""
    packed = [np.sort(pack(*(np.array(x) for x in zip(*e)))) for e in events_per_user]
    group = (np.arange(n_items) % 4).astype(np.int32)
    return Dataset(
        user_ptr=np.concatenate([[0], np.cumsum([len(x) for x in packed])]),
        events=np.concatenate(packed),
        user_ids=np.arange(len(packed)),
        item_ids=np.arange(n_items),
        active=np.arange(n_items) % 10 != 0,  # каждое десятое снято с публикации
        microcat=(group // 2).astype(np.int16),
        group=group,
        place=(np.arange(n_items) % 8).astype(np.int32),
    )


def random_events(seed=0):
    rng = np.random.default_rng(seed)
    return [
        list(zip(
            rng.integers(0, N_ITEMS, PER_USER),
            rng.integers(-5 * DAY, 0, PER_USER),
            rng.choice([0, 0, 0, 1, 2], PER_USER),
        ))
        for _ in range(N_USERS)
    ]


def answers(data, cutoff):
    recommender = Recommender(data, cutoff)
    user, anchor, t = simulate_requests(data, recommender.snap)
    cand, matrix = recommender.candidates(user, anchor, t)
    return user, anchor, cand, matrix


def test_pack_roundtrip():
    for item, t, kind in [(0, -28 * DAY, 0), (10_349_821, -1, 2), (7, -HOUR, 1)]:
        event = pack(np.array([item]), np.array([t]), np.array([kind]))[0]
        assert unpack(event) == (item, t, kind)


def test_segments_are_sorted_by_group_and_time():
    data = make_dataset(random_events())
    snap = build_snapshot(data, 0)
    for s in range(len(snap.seg_user)):
        part = slice(snap.seg_ptr[s], snap.seg_ptr[s + 1])
        assert (data.group[snap.pair_item[part]] == snap.seg_group[s]).all()
        assert (np.diff(snap.pair_last[part]) >= 0).all()
        assert len(set(snap.pair_item[part])) == part.stop - part.start
    keys = list(zip(snap.seg_user, snap.seg_group))
    assert keys == sorted(set(keys))


def test_recommendations_obey_the_rules():
    data = make_dataset(random_events())
    user, anchor, cand, _ = answers(data, 0)
    messaged = {
        (u, unpack(e)[0])
        for u in range(N_USERS)
        for e in data.events[data.user_ptr[u] : data.user_ptr[u + 1]]
        if unpack(e)[2] == MESSAGE
    }
    assert len(user) > 100
    for r in range(len(user)):
        items = cand.item[cand.ptr[r] : cand.ptr[r + 1]]
        assert len(items) and len(set(items)) == len(items)
        assert anchor[r] not in items
        assert data.active[items].all()
        assert (data.group[items] == data.group[anchor[r]]).all()
        assert not any((user[r], i) in messaged for i in items)


def test_future_events_do_not_change_anything():
    """Главная защита от утечки: события после отсечения не влияют ни на что до него."""
    cutoff, events = -DAY, random_events()
    past = [[e for e in row if e[1] < cutoff] or [(0, -5 * DAY, VIEW)] for row in events]
    full, cut = (answers(make_dataset(x), cutoff) for x in (
        [p + [e for e in row if e[1] >= cutoff] for p, row in zip(past, events)], past,
    ))
    assert (full[0] == cut[0]).all() and (full[1] == cut[1]).all()
    assert (full[2].item == cut[2].item).all()
    np.testing.assert_array_equal(full[3], cut[3])


def test_targets_are_first_messages_of_the_next_day():
    hour = -DAY + HOUR
    data = make_dataset([[
        (1, -DAY - 10, VIEW),  # опорное, группа 1
        (5, hour, MESSAGE),  # релевантно
        (9, -3 * DAY, MESSAGE), (9, hour, MESSAGE),  # писал раньше
        (2, hour, MESSAGE),  # другая группа
        (1, hour, MESSAGE),  # само опорное
        (30, hour, MESSAGE),  # снято с публикации
    ]])
    ptr, items = request_targets(data, -DAY, np.array([0]), np.array([1]))
    assert ptr.tolist() == [0, 1] and items.tolist() == [5]


def test_metrics():
    assert ndcg_at_k([3, 1, 2], {3, 1}) == 1.0
    assert np.isclose(ndcg_at_k([9, 3], {3}), 1 / np.log2(3))
    assert ndcg_at_k([], {3}) == 0.0
    assert recall_at_k([1, 2, 3], {3, 4}) == 0.5
