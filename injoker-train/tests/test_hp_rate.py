import numpy as np

from injoker_train.features import WORLD_SCALE
from injoker_train.hp_rate import HP_RATE_KEYS, LiveHpRateTracker, compute_hp_rates


def _arrays(n: int) -> dict[str, np.ndarray]:
    a = {
        "self_cont": np.zeros((n, 62), dtype=np.float16),
        "allies_cont": np.zeros((n, 4, 30), dtype=np.float16),
        "allies_mask": np.zeros((n, 4), dtype=bool),
        "allies_hero_ids": np.zeros((n, 4), dtype=np.int16),
        "enemies_cont": np.zeros((n, 5, 30), dtype=np.float16),
        "enemies_mask": np.zeros((n, 5), dtype=bool),
        "enemies_hero_ids": np.zeros((n, 5), dtype=np.int16),
    }
    for fam in ("ally_creeps", "enemy_creeps"):
        a[f"{fam}_cont"] = np.zeros((n, 16, 9), dtype=np.float16)
        a[f"{fam}_mask"] = np.zeros((n, 16), dtype=bool)
    for fam in ("ally_structs", "enemy_structs"):
        a[f"{fam}_cont"] = np.zeros((n, 4, 12), dtype=np.float16)
        a[f"{fam}_mask"] = np.zeros((n, 4), dtype=bool)
    a["self_cont"][:, 11] = 1.0
    return a


def _creep(a, row, slot, x, ratio):
    a["enemy_creeps_mask"][row, slot] = True
    a["enemy_creeps_cont"][row, slot, 3] = x / WORLD_SCALE
    a["enemy_creeps_cont"][row, slot, 6] = ratio


def test_dropping_creep_gets_negative_rate_even_when_slots_swap():
    a = _arrays(3)
    gt = np.array([10.0, 10.2, 10.4])
    # Creep A (x=1000) loses HP; creep B (x=1100) stays full. Slot order flips at row 2.
    _creep(a, 0, 0, 1000, 0.8)
    _creep(a, 0, 1, 1100, 1.0)
    _creep(a, 1, 0, 1000, 0.7)
    _creep(a, 1, 1, 1100, 1.0)
    _creep(a, 2, 1, 1000, 0.6)
    _creep(a, 2, 0, 1100, 1.0)
    out = compute_hp_rates(a, gt, np.zeros(3, dtype=np.uint64), np.arange(3, dtype=np.uint32))
    ec = out["enemy_creeps_hp_rate"].astype(np.float32)
    assert ec[0, 0] == 0.0  # no history yet
    assert ec[2, 1] < -0.5  # creep A, now in slot 1, still dropping
    assert abs(ec[2, 0]) < 1e-3  # creep B steady


def test_live_tracker_matches_batch_computation():
    a = _arrays(4)
    gt = np.array([5.0, 5.15, 5.3, 5.45])
    for i, r in enumerate((1.0, 0.9, 0.85, 0.6)):
        _creep(a, i, 0, 500 + 10 * i, r)
    a["self_cont"][:, 11] = [1.0, 0.95, 0.9, 0.9]
    ref = compute_hp_rates(a, gt, np.zeros(4, dtype=np.uint64), np.arange(4, dtype=np.uint32))
    tr = LiveHpRateTracker()
    for i in range(4):
        live = tr.update({k: v[i : i + 1] for k, v in a.items()}, float(gt[i]))
        for k in HP_RATE_KEYS:
            np.testing.assert_allclose(live[k][0].astype(np.float32), ref[k][i].astype(np.float32), atol=2e-3)
