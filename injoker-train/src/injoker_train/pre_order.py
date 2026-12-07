"""Re-pair each action phrase with the state observed *before* it was issued.

A Parquet row at tick T holds the state snapshot at T plus the orders issued in (T_prev, T].
The snapshot is therefore taken *after* those orders already acted on the hero, which leaks the
answer into the input: facing already points at the move target, `is_attacking` is already
cleared by a Move order (0.1% vs 5.9% one row earlier), the newest active orb already equals the
orb just pressed (96% vs 75%). A behaviour-cloned model learns those shortcuts and, live (where it
only ever sees the pre-order state), they turn into feedback loops: walk where you face, never
move while attacking, keep pressing the newest orb.

The fix: train on (state[i-1], action[i]). That is exactly the live situation - the bot sees the
state at T_prev and must choose the orders for the next window. Two parts of a phrase reference
the state they were tokenized against and are re-expressed relative to row i-1:
  * Target slot tokens (EnemyCreep(3), EnemyHero(0), ...) index entities sorted by distance at
    row i; they are remapped to the same entity's slot at row i-1 (heroes by hero id, everything
    else by nearest world position in the same family).
  * PolarAngle/PolarDist are offsets from Invoker's row-i position; the bin centre is shifted by
    Invoker's movement between the two rows and re-quantized.
"""

from __future__ import annotations

import math

import numpy as np

from injoker_train.dota_mappings import POLAR_DIST_BINS, POLAR_DIST_EDGES
from injoker_train.features import WORLD_SCALE
from injoker_train.tokens import (
    PAD_ID,
    POLAR_ANGLE_END,
    POLAR_ANGLE_START,
    POLAR_DIST_END,
    POLAR_DIST_START,
)

ACTION_FIELDS = ("action_in", "action_target")

# (first token id, slot count, cont field, world-x dim, world-y dim, hero-id field or None)
_TARGET_FAMILIES: tuple[tuple[int, int, str, int, int, str | None], ...] = (
    (194, 4, "allies_cont", 3, 4, "allies_hero_ids"),
    (198, 5, "enemies_cont", 5, 6, "enemies_hero_ids"),
    (203, 16, "ally_creeps_cont", 3, 4, None),
    (219, 16, "enemy_creeps_cont", 3, 4, None),
    (235, 4, "ally_structs_cont", 4, 5, None),
    (239, 4, "enemy_structs_cont", 4, 5, None),
    (243, 2, "rune_cont", 3, 4, None),
    (245, 2, "forge_cont", 3, 4, None),
)
_MASK_FIELD = {
    "allies_cont": "allies_mask",
    "enemies_cont": "enemies_mask",
    "ally_creeps_cont": "ally_creeps_mask",
    "enemy_creeps_cont": "enemy_creeps_mask",
    "ally_structs_cont": "ally_structs_mask",
    "enemy_structs_cont": "enemy_structs_mask",
    "rune_cont": "rune_mask",
    "forge_cont": "forge_mask",
}
# A creep walks ~45 units and a hero ~90 units in one 8-tick row gap; blinks/TPs don't match.
_MAX_MATCH_DIST = 250.0
_SELF_X, _SELF_Y = 6, 7
_N_ANGLE = POLAR_ANGLE_END - POLAR_ANGLE_START + 1
_EDGES = np.asarray(POLAR_DIST_EDGES, dtype=np.float64)


def _slot_maps(post: dict[str, np.ndarray], pre: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Per family: int array [N, S] mapping a row-i slot to the row-(i-1) slot (-1 = no match)."""
    maps = []
    for _start, n_slots, cont_key, xd, yd, id_key in _TARGET_FAMILIES:
        if cont_key not in post:
            maps.append(np.full((len(next(iter(post.values()))), n_slots), -1, dtype=np.int64))
            continue
        mk = _MASK_FIELD[cont_key]
        m_post = post[mk][:, :n_slots].astype(bool)
        m_pre = pre[mk][:, :n_slots].astype(bool)
        if id_key is not None:
            ids_post = post[id_key][:, :n_slots].astype(np.int64)
            ids_pre = pre[id_key][:, :n_slots].astype(np.int64)
            same = (ids_post[:, :, None] == ids_pre[:, None, :]) & m_post[:, :, None] & m_pre[:, None, :]
            same &= ids_post[:, :, None] > 0
            best = same.argmax(axis=-1)
            ok = same.any(axis=-1)
        else:
            xy_post = post[cont_key][:, :n_slots, [xd, yd]].astype(np.float32) * WORLD_SCALE
            xy_pre = pre[cont_key][:, :n_slots, [xd, yd]].astype(np.float32) * WORLD_SCALE
            d = np.linalg.norm(xy_post[:, :, None, :] - xy_pre[:, None, :, :], axis=-1)
            d = np.where(m_pre[:, None, :], d, np.inf)
            best = d.argmin(axis=-1)
            ok = (np.take_along_axis(d, best[..., None], axis=-1)[..., 0] <= _MAX_MATCH_DIST) & m_post
        maps.append(np.where(ok, best, -1))
    return maps


def _requantize_polar(tokens: np.ndarray, move_xy: np.ndarray) -> np.ndarray:
    """Shifts every (PolarAngle, PolarDist) pair in [N, L] by the per-row Invoker movement [N, 2]."""
    out = tokens.copy()
    is_ang = (tokens >= POLAR_ANGLE_START) & (tokens <= POLAR_ANGLE_END)
    rows, cols = np.nonzero(is_ang[:, :-1])
    if rows.size == 0:
        return out
    dist_tok = tokens[rows, cols + 1]
    ok = (dist_tok >= POLAR_DIST_START) & (dist_tok <= POLAR_DIST_END)
    rows, cols, dist_tok = rows[ok], cols[ok], dist_tok[ok]
    a_idx = tokens[rows, cols].astype(np.int64) - POLAR_ANGLE_START
    d_idx = dist_tok.astype(np.int64) - POLAR_DIST_START
    ang = (a_idx + 0.5) * (math.tau / _N_ANGLE)
    radius = np.where(
        d_idx + 1 < len(_EDGES),
        0.5 * (_EDGES[d_idx] + _EDGES[np.minimum(d_idx + 1, len(_EDGES) - 1)]),
        _EDGES[d_idx] + 500.0,
    )
    dx = radius * np.cos(ang) + move_xy[rows, 0]
    dy = radius * np.sin(ang) + move_xy[rows, 1]
    dist = np.hypot(dx, dy)
    new_a = np.minimum(np.floor(np.mod(np.arctan2(dy, dx), math.tau) / math.tau * _N_ANGLE), _N_ANGLE - 1)
    new_d = np.clip(np.searchsorted(_EDGES, dist, side="right") - 1, 0, POLAR_DIST_BINS - 1)
    tiny = dist <= 1e-6
    new_a = np.where(tiny, 0, new_a)
    new_d = np.where(tiny, 0, new_d)
    out[rows, cols] = (new_a + POLAR_ANGLE_START).astype(tokens.dtype)
    out[rows, cols + 1] = (new_d + POLAR_DIST_START).astype(tokens.dtype)
    return out


def shift_episode_to_pre_order(
    data: dict[str, np.ndarray], stats: dict[str, int] | None = None
) -> dict[str, np.ndarray]:
    """Returns a new episode dict of length N-1 pairing state[i-1] with action[i]."""
    n = len(data["action_target"])
    if n < 2:
        return data
    post = {k: v[1:] for k, v in data.items() if k not in ACTION_FIELDS}
    pre = {k: v[:-1] for k, v in data.items() if k not in ACTION_FIELDS}

    maps = _slot_maps(post, pre)
    move_xy = (
        post["self_cont"][:, [_SELF_X, _SELF_Y]].astype(np.float64)
        - pre["self_cont"][:, [_SELF_X, _SELF_Y]].astype(np.float64)
    ) * WORLD_SCALE

    out: dict[str, np.ndarray] = {k: np.ascontiguousarray(v) for k, v in pre.items()}
    for key in ACTION_FIELDS:
        toks = np.array(data[key][1:], copy=True)
        for (start, n_slots, *_), smap in zip(_TARGET_FAMILIES, maps):
            sel = (toks >= start) & (toks < start + n_slots)
            if not sel.any():
                continue
            r, c = np.nonzero(sel)
            old_slot = toks[r, c].astype(np.int64) - start
            new_slot = smap[r, old_slot]
            hit = new_slot >= 0
            toks[r[hit], c[hit]] = (start + new_slot[hit]).astype(toks.dtype)
            if stats is not None and key == "action_target":
                stats["target_tokens"] = stats.get("target_tokens", 0) + int(sel.sum())
                stats["target_unmatched"] = stats.get("target_unmatched", 0) + int((~hit).sum())
                stats["target_slot_changed"] = stats.get("target_slot_changed", 0) + int(
                    (hit & (new_slot != old_slot)).sum()
                )
        toks = _requantize_polar(toks, move_xy)
        toks[data[key][1:] == PAD_ID] = PAD_ID
        out[key] = np.ascontiguousarray(toks)
    if stats is not None:
        stats["rows"] = stats.get("rows", 0) + n - 1
    return out
