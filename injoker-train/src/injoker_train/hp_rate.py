"""Per-entity HP trend features (how fast each unit is losing / gaining HP).

With context_len=1 the model only sees the current HP of every creep, so it cannot time a last
hit: a human watches a creep's HP drop and swings ~0.4s + projectile time early. This module adds,
for Invoker, allied/enemy heroes, creeps and structures, an exponential moving average of the
HP-ratio change per second (time constant 0.5s), scaled and clipped to [-3, 1].

Training and serving share the exact same code path: entities are matched between consecutive
encoded snapshots (heroes by hero id, everything else by nearest world position plus HP
continuity), so a slot's feature means the same thing in both. Rows are ~0.07-0.27s apart in the
replays and ~0.15s apart live; the EMA weight uses the real time gap, so both see the same scale.
"""

from __future__ import annotations

import math

import numpy as np

from injoker_train.features import WORLD_SCALE

TAU_SEC = 0.5
RATE_SCALE = 5.0  # ratio/sec * 5: a creep focused by a wave (~-0.2/s) -> -1.0
RATE_CLIP = (-3.0, 1.0)
_MAX_MATCH_DIST = 250.0
_HP_COST = 500.0  # world units per 1.0 of HP-ratio mismatch when matching by position
_MAX_GAP_SEC = 2.0

# (output key, cont field, mask field, hp-ratio dim, world-x dim, world-y dim, id field, slots)
FAMILIES: tuple[tuple[str, str, str | None, int, int, int, str | None, int], ...] = (
    ("self_hp_rate", "self_cont", None, 11, 6, 7, None, 1),
    ("allies_hp_rate", "allies_cont", "allies_mask", 8, 3, 4, "allies_hero_ids", 4),
    ("enemies_hp_rate", "enemies_cont", "enemies_mask", 10, 5, 6, "enemies_hero_ids", 5),
    ("ally_creeps_hp_rate", "ally_creeps_cont", "ally_creeps_mask", 6, 3, 4, None, 16),
    ("enemy_creeps_hp_rate", "enemy_creeps_cont", "enemy_creeps_mask", 6, 3, 4, None, 16),
    ("ally_structs_hp_rate", "ally_structs_cont", "ally_structs_mask", 7, 4, 5, None, 4),
    ("enemy_structs_hp_rate", "enemy_structs_cont", "enemy_structs_mask", 7, 4, 5, None, 4),
)
HP_RATE_KEYS: tuple[str, ...] = tuple(f[0] for f in FAMILIES)
_OFFSETS = np.cumsum([0] + [f[7] for f in FAMILIES])
TOTAL_SLOTS = int(_OFFSETS[-1])


def _family_view(arrays: dict[str, np.ndarray], fam) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    _key, cont_k, mask_k, hp_d, xd, yd, id_k, n = fam
    cont = arrays[cont_k]
    if cont.ndim == 2:  # self_cont [N, F] -> [N, 1, F]
        cont = cont[:, None, :]
    cont = cont[:, :n].astype(np.float32)
    ratio = cont[..., hp_d]
    xy = cont[..., [xd, yd]] * WORLD_SCALE
    mask = np.ones(ratio.shape, dtype=bool) if mask_k is None else arrays[mask_k][:, :n].astype(bool)
    ids = None if id_k is None else arrays[id_k][:, :n].astype(np.int64)
    return ratio, xy, mask, ids


def _combined_view(arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenated hp ratio [N, TOTAL] and presence mask [N, TOTAL] over all families."""
    rs, ms = [], []
    for fam in FAMILIES:
        r, _xy, m, _ids = _family_view(arrays, fam)
        rs.append(r)
        ms.append(m)
    return np.concatenate(rs, axis=1), np.concatenate(ms, axis=1)


def match_to_previous(post: dict[str, np.ndarray], pre: dict[str, np.ndarray]) -> np.ndarray:
    """[N, TOTAL] index into the previous row's combined slots (TOTAL = no match)."""
    out = []
    for fam, off in zip(FAMILIES, _OFFSETS[:-1]):
        n = fam[7]
        r1, xy1, m1, id1 = _family_view(post, fam)
        r0, xy0, m0, id0 = _family_view(pre, fam)
        if fam[2] is None:  # self: always slot 0 <-> slot 0
            best = np.zeros(r1.shape, dtype=np.int64)
            ok = np.ones(r1.shape, dtype=bool)
        elif id1 is not None:
            same = (id1[:, :, None] == id0[:, None, :]) & m1[:, :, None] & m0[:, None, :] & (id1[:, :, None] > 0)
            best = same.argmax(axis=-1)
            ok = same.any(axis=-1)
        else:
            d = np.linalg.norm(xy1[:, :, None, :] - xy0[:, None, :, :], axis=-1)
            cost = d + _HP_COST * np.abs(r1[:, :, None] - r0[:, None, :])
            cost = np.where(m0[:, None, :] & (d <= _MAX_MATCH_DIST), cost, np.inf)
            best = cost.argmin(axis=-1)
            ok = np.isfinite(np.take_along_axis(cost, best[..., None], axis=-1)[..., 0]) & m1
        out.append(np.where(ok, best + off, TOTAL_SLOTS))
        del n
    return np.concatenate(out, axis=1)


def _ema_step(
    ema_prev: np.ndarray, ratio_prev: np.ndarray, ratio: np.ndarray, mask: np.ndarray, idx: np.ndarray, dt: float
) -> np.ndarray:
    """One EMA update for a single row. ema_prev / ratio_prev are [TOTAL]; idx is [TOTAL]."""
    if not (0.0 < dt <= _MAX_GAP_SEC):
        return np.zeros_like(ratio)
    e_ext = np.append(ema_prev, 0.0)
    r_ext = np.append(ratio_prev, 0.0)
    matched = (idx < TOTAL_SLOTS) & mask
    rate = (ratio - r_ext[idx]) / dt
    a = 1.0 - math.exp(-dt / TAU_SEC)
    prev = e_ext[idx]
    return np.where(matched, prev + a * (rate - prev), 0.0)


def _to_features(ema: np.ndarray) -> np.ndarray:
    return np.clip(ema * RATE_SCALE, *RATE_CLIP)


def _split(feat: np.ndarray) -> dict[str, np.ndarray]:
    return {
        key: np.ascontiguousarray(feat[:, _OFFSETS[i] : _OFFSETS[i + 1]].astype(np.float16))
        for i, key in enumerate(HP_RATE_KEYS)
    }


def compute_hp_rates(
    arrays: dict[str, np.ndarray], game_time_sec: np.ndarray, match_id: np.ndarray, step_idx: np.ndarray
) -> dict[str, np.ndarray]:
    """HP-trend features for every row of an encoded table (rows may be in any order)."""
    n = len(game_time_sec)
    if n == 0:
        return {k: np.zeros((0, f[7]), dtype=np.float16) for k, f in zip(HP_RATE_KEYS, FAMILIES)}
    order = np.lexsort((step_idx, match_id))
    srt = {k: v[order] for k, v in arrays.items()}
    gt = np.asarray(game_time_sec, dtype=np.float64)[order]
    mid = np.asarray(match_id)[order]

    ratio, mask = _combined_view(srt)
    idx = np.full((n, TOTAL_SLOTS), TOTAL_SLOTS, dtype=np.int64)
    if n > 1:
        idx[1:] = match_to_previous({k: v[1:] for k, v in srt.items()}, {k: v[:-1] for k, v in srt.items()})
    ema = np.zeros((n, TOTAL_SLOTS), dtype=np.float64)
    for i in range(1, n):
        if mid[i] != mid[i - 1]:
            continue
        ema[i] = _ema_step(ema[i - 1], ratio[i - 1], ratio[i], mask[i], idx[i], gt[i] - gt[i - 1])
    feat = np.empty_like(ema)
    feat[order] = _to_features(ema)
    return _split(feat)


class LiveHpRateTracker:
    """Same computation as `compute_hp_rates`, one live tick at a time."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.prev: dict[str, np.ndarray] | None = None
        self.prev_ratio: np.ndarray | None = None
        self.prev_t: float | None = None
        self.ema = np.zeros(TOTAL_SLOTS, dtype=np.float64)

    def update(self, arrays_row: dict[str, np.ndarray], game_time_sec: float) -> dict[str, np.ndarray]:
        """arrays_row: encoded fields with a leading batch dim of 1. Returns [1, S] float16 arrays."""
        needed = {f[1] for f in FAMILIES} | {f[2] for f in FAMILIES if f[2]} | {f[6] for f in FAMILIES if f[6]}
        cur = {k: np.asarray(arrays_row[k]) for k in needed}
        ratio, mask = _combined_view(cur)
        if self.prev is None or self.prev_t is None:
            self.ema = np.zeros(TOTAL_SLOTS, dtype=np.float64)
        else:
            idx = match_to_previous(cur, self.prev)[0]
            self.ema = _ema_step(self.ema, self.prev_ratio, ratio[0], mask[0], idx, game_time_sec - self.prev_t)
        self.prev, self.prev_ratio, self.prev_t = cur, ratio[0], float(game_time_sec)
        return _split(_to_features(self.ema)[None, :])
