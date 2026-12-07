"""Live Dota 2 state encoder, rolling-context Decision Transformer runner, and action translator."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from injoker_train.dota_mappings import (
    ALLY_TARGET_SUBJECTS,
    CANONICAL_ITEM_ALIASES,
    CANONICAL_TO_ITEM_NAME,
    ENEMY_TARGET_SUBJECTS,
    ITEM_APPROX_COST,
    ORB_ABILITY_NAMES,
    OTHER_ACTIVE_ITEM_ID,
    SPELL_ABILITY_NAMES,
    SPELL_NAME_TO_IDX,
    TALENT_NAMES,
    canonicalize_item_name,
    cast_subject_allowed,
    hero_name_to_id,
    is_in_mid_corridor,
    minimap_to_world,
    polar_to_delta,
    talent_slot_from_name,
)
from injoker_train.features import (
    CD_SCALE,
    CREEP_KIND_VOCAB_SIZE,
    HERO_VOCAB_SIZE,
    HP_MANA_SCALE,
    ITEM_EMBED_VOCAB_SIZE,
    NUM_ALLY_HERO_SLOTS,
    NUM_CREEP_SLOTS,
    NUM_ENEMY_HERO_SLOTS,
    NUM_FORGE_SPIRIT_SLOTS,
    NUM_INVOKER_ITEM_SLOTS,
    NUM_PROJECTILE_SLOTS,
    NUM_PUBLIC_ITEM_SLOTS,
    NUM_RUNE_SLOTS,
    NUM_STATUS_FLAG_BITS,
    NUM_STRUCTURE_SLOTS,
    NUM_WARD_SLOTS,
    REL_SCALE,
    RTG_SCALE,
    RUNE_TYPE_VOCAB_SIZE,
    STRUCT_KIND_VOCAB_SIZE,
    TIME_SCALE,
    WORLD_SCALE,
    Z_SCALE,
    unpack_status_flags,
)
from injoker_train.hp_rate import LiveHpRateTracker
from injoker_train.model import InvokerDecisionTransformer, ModelConfig
from injoker_train.tokens import (
    ACTION_ATTACK_MOVE,
    ACTION_ATTACK_TARGET,
    ACTION_BUY_ITEM,
    ACTION_CAST_GLOBAL_POSITION,
    ACTION_CAST_NO_TARGET,
    ACTION_CAST_POSITION,
    ACTION_CAST_TARGET,
    ACTION_CAST_TOGGLE,
    ACTION_HOLD_POSITION,
    ACTION_MOVE_DIRECTION,
    ACTION_MOVE_GLOBAL,
    ACTION_MOVE_POSITION,
    ACTION_PICKUP_RUNE,
    ACTION_STOP,
    ACTION_UPGRADE_ABILITY,
    ALLY_CREEP_START,
    ALLY_HERO_START,
    ALLY_STRUCTURE_START,
    BOS_ID,
    DELAY_END,
    DELAY_START,
    ENEMY_CREEP_START,
    ENEMY_HERO_START,
    ENEMY_STRUCTURE_START,
    EOS_ID,
    FORGE_SPIRIT_START,
    INVOKE_ID,
    ITEM_END,
    ITEM_START,
    MINIMAP_X_START,
    MINIMAP_Y_START,
    ORB_END,
    ORB_START,
    PAD_ID,
    POLAR_ANGLE_START,
    POLAR_DIST_START,
    RUNE_START,
    SELF_HERO_ID,
    SPELL_END,
    SPELL_START,
    TALENT_END,
    TALENT_START,
    TARGET_END,
    TARGET_START,
    VOCAB_SIZE,
    GrammarFSM,
    GrammarState,
    decode_phrase,
    target_token_to_embed_idx,
    token_id_to_name,
)

_LOG1P_5000 = float(np.log1p(5000.0))
_LOG1P_40000 = float(np.log1p(40000.0))
_LOG1P_600 = float(np.log1p(600.0))
_LOG1P_500 = float(np.log1p(500.0))

_ORB_TO_IDX: dict[str, int] = {
    "Q": 0,
    "quas": 0,
    "invoker_quas": 0,
    "modifier_invoker_quas_instance": 0,
    "W": 1,
    "wex": 1,
    "invoker_wex": 1,
    "modifier_invoker_wex_instance": 1,
    "E": 2,
    "exort": 2,
    "invoker_exort": 2,
    "modifier_invoker_exort_instance": 2,
}


def _sf(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return f


def _si(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _norm_pos3(ent: dict[str, Any]) -> tuple[float, float, float]:
    pos = ent.get("pos")
    if isinstance(pos, (list, tuple)) and len(pos) >= 2:
        return (_sf(pos[0]), _sf(pos[1]), _sf(pos[2]) if len(pos) > 2 else 0.0)
    return (_sf(ent.get("x")), _sf(ent.get("y")), _sf(ent.get("z")))


def _norm_facing_rad(ent: dict[str, Any]) -> float:
    if "facing_rad" in ent and ent["facing_rad"] is not None:
        return _sf(ent["facing_rad"])
    if "facing_deg" in ent and ent["facing_deg"] is not None:
        return math.radians(_sf(ent["facing_deg"]))
    return 0.0


def _dist2d(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x1 - x2, y1 - y2)


def _resolve_hero_id(ent: dict[str, Any]) -> int:
    if ent.get("hero_id"):
        hid = _si(ent["hero_id"])
        if 0 < hid < HERO_VOCAB_SIZE:
            return hid
    name = str(ent.get("hero_name") or ent.get("name") or "")
    return hero_name_to_id(name)


def _resolve_orb_idx(raw: Any) -> int:
    if isinstance(raw, (int, np.integer)):
        i = int(raw)
        return i if 0 <= i <= 2 else -1
    if isinstance(raw, str):
        return _ORB_TO_IDX.get(raw, -1)
    return -1


def _resolve_spell_idx(raw: Any) -> int:
    if isinstance(raw, (int, np.integer)):
        i = int(raw)
        return i if 0 <= i <= 9 else -1
    if isinstance(raw, str):
        return SPELL_NAME_TO_IDX.get(raw, -1)
    return -1


def _encode_public_items_row(items: Any) -> np.ndarray:
    """Packs up to 6 public hero items into embedded token IDs (`0` = empty, `1..=36` = item+1)."""
    out = np.zeros(NUM_PUBLIC_ITEM_SLOTS, dtype=np.int64)
    if not isinstance(items, list):
        return out
    for idx, it in enumerate(items[:NUM_PUBLIC_ITEM_SLOTS]):
        if isinstance(it, dict):
            slot = _si(it.get("slot", idx), idx)
            if not (0 <= slot < NUM_PUBLIC_ITEM_SLOTS):
                continue
            cid = (
                _si(it["canonical_id"], -1)
                if "canonical_id" in it and it["canonical_id"] is not None
                else canonicalize_item_name(str(it.get("name", "")))
            )
            if cid >= 0:
                out[slot] = min(cid + 1, ITEM_EMBED_VOCAB_SIZE - 1)
        elif isinstance(it, (int, np.integer)):
            cid = int(it)
            if cid >= 0:
                out[idx] = min(cid + 1, ITEM_EMBED_VOCAB_SIZE - 1)
        elif isinstance(it, str) and it:
            out[idx] = min(canonicalize_item_name(it) + 1, ITEM_EMBED_VOCAB_SIZE - 1)
    return out


@dataclass
class SlotContext:
    """Resolved runtime metadata and legality sets for one live tick."""

    invoker_pos: tuple[float, float, float]
    invoker_is_alive: bool
    invoker_mana: float
    invoker_gold: int
    ability_points: int
    orb_levels: tuple[int, int, int]
    active_orb_count: int
    invoke_ready: bool
    invoked_ready_spells: set[int] = field(default_factory=set)
    ready_items: set[int] = field(default_factory=set)
    other_active_item_names: list[str] = field(default_factory=list)
    upgradable_orb_indices: set[int] = field(default_factory=set)
    upgradable_invoke: bool = False
    upgradable_talent_slots: set[int] = field(default_factory=set)
    talent_slot_to_name: dict[int, str] = field(default_factory=dict)

    slot_to_entity: dict[int, dict[str, Any]] = field(default_factory=dict)
    present_ally_hero_slots: set[int] = field(default_factory=set)
    present_enemy_hero_slots: set[int] = field(default_factory=set)
    attackable_slots: set[int] = field(default_factory=set)
    ally_target_slots: set[int] = field(default_factory=set)
    enemy_target_slots: set[int] = field(default_factory=set)
    present_rune_slots: set[int] = field(default_factory=set)

    team_id: int = 0
    game_time_sec: float = 0.0
    hp_ratio: float = 1.0
    mana_ratio: float = 1.0
    invoker_level: int = 1
    owned_item_counts: dict[str, int] = field(default_factory=dict)
    nearest_unit_dist: float = math.inf
    nearest_ally_creep_dist: float = math.inf
    nearest_enemy_dist: float = math.inf
    active_orbs: tuple[int, ...] = ()


class LiveStateEncoder:
    """Canonicalizes a live Dota 2 JSON observation into `schema_version=2` model tensors."""

    def __init__(self, zero_self_attacking: bool = True) -> None:
        self.enemy_mid_key: str | None = None
        self.last_game_time: float | None = None
        self.zero_self_attacking = bool(zero_self_attacking)
        self.hp_tracker = LiveHpRateTracker()

    def reset(self) -> None:
        self.enemy_mid_key = None
        self.last_game_time = None
        if hasattr(self, "hp_tracker"):
            self.hp_tracker.reset()

    def _update_mid_opponent(self, enemies: list[dict[str, Any]], game_time_sec: float) -> None:
        if self.enemy_mid_key is not None or game_time_sec > 300.0:
            return
        for en in enemies:
            if not en.get("visible", False) or not en.get("is_alive", True):
                continue
            ex, ey, _ = _norm_pos3(en)
            if is_in_mid_corridor(ex, ey):
                key = str(en.get("hero_name") or en.get("name") or en.get("uid") or "")
                if key:
                    self.enemy_mid_key = key
                    return

    def encode_tick(
        self, obs: dict[str, Any], default_rtg: float = 20.0
    ) -> tuple[dict[str, torch.Tensor], SlotContext]:
        """Encodes one raw observation dict into `[1, 1, ...]` torch tensors + `SlotContext`."""
        game_time = _sf(obs.get("game_time_sec"), 0.0)
        if self.last_game_time is not None and game_time < self.last_game_time - 10.0:
            self.reset()
        self.last_game_time = game_time

        inv = obs.get("invoker") or {}
        inv_x, inv_y, inv_z = _norm_pos3(inv)
        inv_xy = np.array([[inv_x, inv_y]], dtype=np.float32)

        slot_to_entity: dict[int, dict[str, Any]] = {}
        uid_to_target_token: dict[int, int] = {}

        inv_uid = _si(inv.get("uid", -1), -1)
        slot_to_entity[SELF_HERO_ID] = {
            "uid": inv_uid,
            "x": inv_x,
            "y": inv_y,
            "z": inv_z,
            "is_alive": bool(inv.get("is_alive", True)),
            "visible": True,
        }
        if inv_uid > 0:
            uid_to_target_token[inv_uid] = SELF_HERO_ID

        # ---- Allies (sort by (hero_id, uid), cap 4) ----
        raw_allies = [dict(a) for a in (obs.get("allies") or []) if isinstance(a, dict)]
        raw_allies.sort(key=lambda a: (_resolve_hero_id(a), _si(a.get("uid"), 0)))
        allies = raw_allies[:NUM_ALLY_HERO_SLOTS]

        allies_mask = np.zeros((1, NUM_ALLY_HERO_SLOTS), dtype=bool)
        allies_hero_ids = np.zeros((1, NUM_ALLY_HERO_SLOTS), dtype=np.int64)
        allies_item_ids = np.zeros((1, NUM_ALLY_HERO_SLOTS, NUM_PUBLIC_ITEM_SLOTS), dtype=np.int64)
        allies_cont = np.zeros((1, NUM_ALLY_HERO_SLOTS, 24), dtype=np.float32)
        present_ally_hero_slots: set[int] = set()
        ally_target_slots: set[int] = {SELF_HERO_ID}

        for idx, al in enumerate(allies):
            allies_mask[0, idx] = True
            hid = _resolve_hero_id(al)
            allies_hero_ids[0, idx] = hid if 0 <= hid < HERO_VOCAB_SIZE else 0
            ax, ay, az = _norm_pos3(al)
            afac = _norm_facing_rad(al)
            ahp = max(_sf(al.get("hp"), 0.0), 0.0)
            amax_hp = max(_sf(al.get("max_hp"), 1.0), 1.0)
            amana = max(_sf(al.get("mana"), 0.0), 0.0)
            amax_mana = max(_sf(al.get("max_mana"), 1.0), 1.0)
            alvl = _sf(al.get("level"), 1.0)
            aalive = 1.0 if al.get("is_alive", True) else 0.0
            ault = max(_sf(al.get("ult_cooldown"), 0.0), 0.0)
            atp = max(_sf(al.get("tp_cooldown"), 0.0), 0.0)
            aflags = unpack_status_flags(np.array([_si(al.get("status_flags"), 0)], dtype=np.int64))[0]

            allies_cont[0, idx, :14] = np.array(
                [
                    1.0,
                    _clip((ax - inv_x) / REL_SCALE, -3.0, 3.0),
                    _clip((ay - inv_y) / REL_SCALE, -3.0, 3.0),
                    _clip(ax / WORLD_SCALE, -1.2, 1.2),
                    _clip(ay / WORLD_SCALE, -1.2, 1.2),
                    _clip(az / Z_SCALE, -1.0, 1.0),
                    math.sin(afac),
                    math.cos(afac),
                    _clip(ahp / amax_hp, 0.0, 1.0),
                    _clip(amana / amax_mana, 0.0, 1.0),
                    _clip(alvl / 30.0, 0.0, 1.0),
                    aalive,
                    _clip(ault / CD_SCALE, 0.0, 4.0),
                    _clip(atp / CD_SCALE, 0.0, 2.0),
                ],
                dtype=np.float32,
            )
            allies_cont[0, idx, 14:] = aflags
            allies_item_ids[0, idx] = _encode_public_items_row(al.get("items"))

            tok = ALLY_HERO_START + idx
            auid = _si(al.get("uid"), -1)
            slot_to_entity[tok] = {
                "uid": auid,
                "x": ax,
                "y": ay,
                "z": az,
                "is_alive": bool(al.get("is_alive", True)),
                "visible": True,
            }
            if auid > 0:
                uid_to_target_token[auid] = tok
            if al.get("is_alive", True):
                present_ally_hero_slots.add(tok)
                ally_target_slots.add(tok)

        # ---- Enemies (pin mid opponent at slot 0, sort remainder by (hero_id, uid), cap 5) ----
        raw_enemies = [dict(e) for e in (obs.get("enemies") or []) if isinstance(e, dict)]
        self._update_mid_opponent(raw_enemies, game_time)
        if self.enemy_mid_key is not None:
            mid_idx = next(
                (
                    i
                    for i, en in enumerate(raw_enemies)
                    if str(en.get("hero_name") or en.get("name") or en.get("uid") or "")
                    == self.enemy_mid_key
                ),
                None,
            )
            if mid_idx is not None:
                mid_ent = raw_enemies.pop(mid_idx)
                raw_enemies.sort(key=lambda e: (_resolve_hero_id(e), _si(e.get("uid"), 0)))
                enemies = [mid_ent, *raw_enemies][:NUM_ENEMY_HERO_SLOTS]
            else:
                raw_enemies.sort(key=lambda e: (_resolve_hero_id(e), _si(e.get("uid"), 0)))
                enemies = raw_enemies[:NUM_ENEMY_HERO_SLOTS]
        else:
            raw_enemies.sort(key=lambda e: (_resolve_hero_id(e), _si(e.get("uid"), 0)))
            enemies = raw_enemies[:NUM_ENEMY_HERO_SLOTS]

        enemies_mask = np.zeros((1, NUM_ENEMY_HERO_SLOTS), dtype=bool)
        enemies_hero_ids = np.zeros((1, NUM_ENEMY_HERO_SLOTS), dtype=np.int64)
        enemies_item_ids = np.zeros((1, NUM_ENEMY_HERO_SLOTS, NUM_PUBLIC_ITEM_SLOTS), dtype=np.int64)
        enemies_cont = np.zeros((1, NUM_ENEMY_HERO_SLOTS, 29), dtype=np.float32)
        present_enemy_hero_slots: set[int] = set()
        attackable_slots: set[int] = set()
        enemy_target_slots: set[int] = set()

        for idx, en in enumerate(enemies):
            enemies_mask[0, idx] = True
            hid = _resolve_hero_id(en)
            enemies_hero_ids[0, idx] = hid if 0 <= hid < HERO_VOCAB_SIZE else 0
            vis = bool(en.get("visible", False))
            fog_s = _sf(en.get("fog_s", en.get("time_since_last_seen")), 0.0)
            ex, ey, ez = _norm_pos3(en)
            efac = _norm_facing_rad(en)
            ehp = max(_sf(en.get("hp"), 0.0), 0.0)
            emax_hp = max(_sf(en.get("max_hp"), 1.0), 1.0)
            emana = max(_sf(en.get("mana"), 0.0), 0.0)
            emax_mana = max(_sf(en.get("max_mana"), 1.0), 1.0)
            edmg = _sf(en.get("attack_damage"), 0.0)
            ems = _sf(en.get("move_speed"), 0.0)
            elvl = _sf(en.get("level"), 1.0)
            ealive = bool(en.get("is_alive", True))
            earmor = _sf(en.get("armor"), 0.0)
            eatk = 1.0 if en.get("is_attacking", False) else 0.0
            eflags = unpack_status_flags(np.array([_si(en.get("status_flags"), 0)], dtype=np.int64))[0]

            enemies_cont[0, idx, :19] = np.array(
                [
                    1.0,
                    1.0 if vis else 0.0,
                    math.log1p(_clip(fog_s, 0.0, 600.0)) / _LOG1P_600,
                    _clip((ex - inv_x) / REL_SCALE, -3.0, 3.0),
                    _clip((ey - inv_y) / REL_SCALE, -3.0, 3.0),
                    _clip(ex / WORLD_SCALE, -1.2, 1.2),
                    _clip(ey / WORLD_SCALE, -1.2, 1.2),
                    _clip(ez / Z_SCALE, -1.0, 1.0),
                    math.sin(efac),
                    math.cos(efac),
                    _clip(ehp / emax_hp, 0.0, 1.0),
                    _clip(emana / emax_mana, 0.0, 1.0),
                    _clip(edmg / 300.0, 0.0, 2.5),
                    _clip(ems / 600.0, 0.0, 1.5),
                    _clip(elvl / 30.0, 0.0, 1.0),
                    1.0 if ealive else 0.0,
                    _clip(emax_hp / HP_MANA_SCALE, 0.0, 2.0),
                    _clip(earmor / 30.0, -0.5, 2.0),
                    eatk,
                ],
                dtype=np.float32,
            )
            enemies_cont[0, idx, 19:] = eflags
            enemies_item_ids[0, idx] = _encode_public_items_row(en.get("items"))

            tok = ENEMY_HERO_START + idx
            euid = _si(en.get("uid"), -1)
            slot_to_entity[tok] = {
                "uid": euid,
                "x": ex,
                "y": ey,
                "z": ez,
                "is_alive": ealive,
                "visible": vis,
            }
            if euid > 0:
                uid_to_target_token[euid] = tok
            if vis and ealive and euid > 0:
                present_enemy_hero_slots.add(tok)
                attackable_slots.add(tok)
                enemy_target_slots.add(tok)

        # ---- Creeps & Forge Spirits (sorted nearest 2D distance then uid) ----
        def sort_nearest(items: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
            items.sort(
                key=lambda c: (
                    _dist2d(*_norm_pos3(c)[:2], inv_x, inv_y),
                    _si(c.get("uid"), 0),
                )
            )
            return items[:cap]

        forge_list = sort_nearest(
            [dict(f) for f in (obs.get("forge_spirits") or []) if isinstance(f, dict)],
            NUM_FORGE_SPIRIT_SLOTS,
        )
        forge_cont = np.zeros((1, NUM_FORGE_SPIRIT_SLOTS, 9), dtype=np.float32)
        forge_mask = np.zeros((1, NUM_FORGE_SPIRIT_SLOTS), dtype=bool)
        for idx, fg in enumerate(forge_list):
            forge_mask[0, idx] = True
            fx, fy, fz = _norm_pos3(fg)
            fhp = _clip(_sf(fg.get("hp"), 0.0), 0.0, 5000.0)
            fmax = max(_sf(fg.get("max_hp"), 1.0), 1.0)
            forge_cont[0, idx] = np.array(
                [
                    1.0,
                    _clip((fx - inv_x) / REL_SCALE, -2.0, 2.0),
                    _clip((fy - inv_y) / REL_SCALE, -2.0, 2.0),
                    _clip(fx / WORLD_SCALE, -1.2, 1.2),
                    _clip(fy / WORLD_SCALE, -1.2, 1.2),
                    _clip(fz / Z_SCALE, -1.0, 1.0),
                    _clip(fhp / fmax, 0.0, 1.0),
                    _clip(fhp / 1000.0, 0.0, 2.0),
                    1.0 if fg.get("is_attacking", False) else 0.0,
                ],
                dtype=np.float32,
            )
            tok = FORGE_SPIRIT_START + idx
            fuid = _si(fg.get("uid"), -1)
            slot_to_entity[tok] = {
                "uid": fuid,
                "x": fx,
                "y": fy,
                "z": fz,
                "is_alive": fhp > 0.0,
                "visible": True,
            }
            if fuid > 0:
                uid_to_target_token[fuid] = tok
                if fhp > 0.0:
                    ally_target_slots.add(tok)

        def pack_creeps(
            raw_list: list[dict[str, Any]], token_base: int, is_ally: bool
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            creeps = sort_nearest([dict(c) for c in raw_list if isinstance(c, dict)], NUM_CREEP_SLOTS)
            cont = np.zeros((1, NUM_CREEP_SLOTS, 9), dtype=np.float32)
            kinds = np.zeros((1, NUM_CREEP_SLOTS), dtype=np.int64)
            mask = np.zeros((1, NUM_CREEP_SLOTS), dtype=bool)
            for idx, cr in enumerate(creeps):
                mask[0, idx] = True
                kind_idx = max(0, min(_si(cr.get("kind"), 0), CREEP_KIND_VOCAB_SIZE - 2))
                kinds[0, idx] = kind_idx + 1
                cx, cy, cz = _norm_pos3(cr)
                chp = _clip(_sf(cr.get("hp"), 0.0), 0.0, 20000.0)
                cmax = max(_sf(cr.get("max_hp"), 1.0), 1.0)
                hp_ratio = _clip(chp / cmax, 0.0, 1.0)
                cont[0, idx] = np.array(
                    [
                        1.0,
                        _clip((cx - inv_x) / REL_SCALE, -2.0, 2.0),
                        _clip((cy - inv_y) / REL_SCALE, -2.0, 2.0),
                        _clip(cx / WORLD_SCALE, -1.2, 1.2),
                        _clip(cy / WORLD_SCALE, -1.2, 1.2),
                        _clip(cz / Z_SCALE, -1.0, 1.0),
                        hp_ratio,
                        _clip(math.log1p(chp) / _LOG1P_5000, 0.0, 1.5),
                        1.0 if cr.get("is_attacking", False) else 0.0,
                    ],
                    dtype=np.float32,
                )
                tok = token_base + idx
                cuid = _si(cr.get("uid"), -1)
                slot_to_entity[tok] = {
                    "uid": cuid,
                    "x": cx,
                    "y": cy,
                    "z": cz,
                    "is_alive": chp > 0.0,
                    "visible": True,
                }
                if cuid > 0:
                    uid_to_target_token[cuid] = tok
                    if chp > 0.0:
                        if is_ally:
                            ally_target_slots.add(tok)
                            if hp_ratio < 0.5:
                                attackable_slots.add(tok)
                        else:
                            attackable_slots.add(tok)
                            enemy_target_slots.add(tok)
            return cont, kinds, mask

        ally_creeps_cont, ally_creeps_kinds, ally_creeps_mask = pack_creeps(
            obs.get("ally_creeps") or [], ALLY_CREEP_START, is_ally=True
        )
        enemy_creeps_cont, enemy_creeps_kinds, enemy_creeps_mask = pack_creeps(
            obs.get("enemy_creeps") or [], ENEMY_CREEP_START, is_ally=False
        )

        # ---- Structures (alive nearest-first, cap 4 each) ----
        def sort_structs(raw_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
            arr = [dict(s) for s in raw_list if isinstance(s, dict)]
            arr.sort(
                key=lambda s: (
                    not bool(s.get("is_alive", True)),
                    _dist2d(*_norm_pos3(s)[:2], inv_x, inv_y),
                    _si(s.get("uid"), 0),
                )
            )
            return arr[:NUM_STRUCTURE_SLOTS]

        ally_structs = sort_structs(obs.get("ally_structures") or [])
        enemy_structs = sort_structs(obs.get("enemy_structures") or [])

        # First pass assigns structure entity UIDs so towers targeting towers also resolve cleanly
        for base, slist, is_ally in (
            (ALLY_STRUCTURE_START, ally_structs, True),
            (ENEMY_STRUCTURE_START, enemy_structs, False),
        ):
            for idx, st in enumerate(slist):
                tok = base + idx
                suid = _si(st.get("uid"), -1)
                sx, sy, sz = _norm_pos3(st)
                alive = bool(st.get("is_alive", True))
                vis = bool(st.get("visible", True))
                invuln = bool(st.get("invulnerable", False))
                slot_to_entity[tok] = {
                    "uid": suid,
                    "x": sx,
                    "y": sy,
                    "z": sz,
                    "is_alive": alive,
                    "visible": vis,
                }
                if suid > 0:
                    uid_to_target_token[suid] = tok
                    if (
                        not is_ally
                        and alive
                        and vis
                        and not invuln
                        and _dist2d(sx, sy, inv_x, inv_y) <= 1400.0
                    ):
                        attackable_slots.add(tok)
                        enemy_target_slots.add(tok)

        # ---- Runes (nearest-first, cap 2) ----
        runes = sort_nearest(
            [dict(r) for r in (obs.get("runes") or []) if isinstance(r, dict)],
            NUM_RUNE_SLOTS,
        )
        rune_cont = np.zeros((1, NUM_RUNE_SLOTS, 6), dtype=np.float32)
        rune_types = np.zeros((1, NUM_RUNE_SLOTS), dtype=np.int64)
        rune_mask = np.zeros((1, NUM_RUNE_SLOTS), dtype=bool)
        present_rune_slots: set[int] = set()
        for idx, rn in enumerate(runes):
            rune_mask[0, idx] = True
            rt_idx = max(0, min(_si(rn.get("rune_type"), 10), RUNE_TYPE_VOCAB_SIZE - 2))
            rune_types[0, idx] = rt_idx + 1
            rx, ry, rz = _norm_pos3(rn)
            rune_cont[0, idx] = np.array(
                [
                    1.0,
                    _clip((rx - inv_x) / REL_SCALE, -2.5, 2.5),
                    _clip((ry - inv_y) / REL_SCALE, -2.5, 2.5),
                    _clip(rx / WORLD_SCALE, -1.2, 1.2),
                    _clip(ry / WORLD_SCALE, -1.2, 1.2),
                    _clip(rz / Z_SCALE, -1.0, 1.0),
                ],
                dtype=np.float32,
            )
            tok = RUNE_START + idx
            ruid = _si(rn.get("uid"), -1)
            slot_to_entity[tok] = {
                "uid": ruid,
                "rune_id": rn.get("rune_id"),
                "x": rx,
                "y": ry,
                "z": rz,
                "is_alive": True,
                "visible": True,
            }
            if ruid > 0:
                uid_to_target_token[ruid] = tok
            present_rune_slots.add(tok)

        def encode_structs(
            slist: list[dict[str, Any]]
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            cont = np.zeros((1, NUM_STRUCTURE_SLOTS, 10), dtype=np.float32)
            kinds = np.zeros((1, NUM_STRUCTURE_SLOTS), dtype=np.int64)
            targets = np.zeros((1, NUM_STRUCTURE_SLOTS), dtype=np.int64)
            mask = np.zeros((1, NUM_STRUCTURE_SLOTS), dtype=bool)
            for idx, st in enumerate(slist):
                mask[0, idx] = True
                sk = max(0, min(_si(st.get("kind"), 0), STRUCT_KIND_VOCAB_SIZE - 2))
                kinds[0, idx] = sk + 1
                tier = _clip(_sf(st.get("tier"), 0.0), 0.0, 4.0) / 4.0
                sx, sy, sz = _norm_pos3(st)
                if "hp_ratio" in st and st["hp_ratio"] is not None:
                    hp_ratio = _clip(_sf(st["hp_ratio"], 0.0), 0.0, 1.0)
                else:
                    hp_ratio = _clip(
                        _sf(st.get("hp"), 0.0) / max(_sf(st.get("max_hp"), 1.0), 1.0), 0.0, 1.0
                    )
                alive_f = 1.0 if st.get("is_alive", True) else 0.0
                tgt_uid = _si(st.get("target_uid"), -1)
                tgt_tok = uid_to_target_token.get(tgt_uid, -1)
                tgt_emb = int(target_token_to_embed_idx(np.array([tgt_tok], dtype=np.int64))[0])
                targets[0, idx] = tgt_emb
                cont[0, idx] = np.array(
                    [
                        1.0,
                        tier,
                        _clip((sx - inv_x) / REL_SCALE, -2.5, 2.5),
                        _clip((sy - inv_y) / REL_SCALE, -2.5, 2.5),
                        _clip(sx / WORLD_SCALE, -1.2, 1.2),
                        _clip(sy / WORLD_SCALE, -1.2, 1.2),
                        _clip(sz / Z_SCALE, -1.0, 1.0),
                        hp_ratio,
                        alive_f,
                        1.0 if tgt_emb > 0 else 0.0,
                    ],
                    dtype=np.float32,
                )
            return cont, kinds, targets, mask

        ally_structs_cont, ally_structs_kinds, ally_structs_targets, ally_structs_mask = encode_structs(
            ally_structs
        )
        enemy_structs_cont, enemy_structs_kinds, enemy_structs_targets, enemy_structs_mask = encode_structs(
            enemy_structs
        )

        # ---- Projectiles (nearest-first, cap 12) ----
        projs = sort_nearest(
            [dict(p) for p in (obs.get("projectiles") or []) if isinstance(p, dict)],
            NUM_PROJECTILE_SLOTS,
        )
        proj_cont = np.zeros((1, NUM_PROJECTILE_SLOTS, 8), dtype=np.float32)
        proj_targets = np.zeros((1, NUM_PROJECTILE_SLOTS), dtype=np.int64)
        proj_mask = np.zeros((1, NUM_PROJECTILE_SLOTS), dtype=bool)
        for idx, pr in enumerate(projs):
            proj_mask[0, idx] = True
            px, py, pz = _norm_pos3(pr)
            tgt_uid = _si(pr.get("target_uid"), -1)
            tgt_tok = uid_to_target_token.get(tgt_uid, -1)
            proj_targets[0, idx] = int(target_token_to_embed_idx(np.array([tgt_tok], dtype=np.int64))[0])
            proj_cont[0, idx] = np.array(
                [
                    1.0,
                    1.0 if pr.get("is_ally", False) else 0.0,
                    _clip((px - inv_x) / REL_SCALE, -2.0, 2.0),
                    _clip((py - inv_y) / REL_SCALE, -2.0, 2.0),
                    _clip(px / WORLD_SCALE, -1.2, 1.2),
                    _clip(py / WORLD_SCALE, -1.2, 1.2),
                    _clip(pz / Z_SCALE, -1.0, 1.0),
                    _clip(_sf(pr.get("move_speed"), 0.0) / 2000.0, 0.0, 2.0),
                ],
                dtype=np.float32,
            )

        # ---- Ally wards (nearest-first, cap 6) ----
        wards = sort_nearest(
            [dict(w) for w in (obs.get("ally_wards") or []) if isinstance(w, dict)],
            NUM_WARD_SLOTS,
        )
        ward_cont = np.zeros((1, NUM_WARD_SLOTS, 6), dtype=np.float32)
        ward_mask = np.zeros((1, NUM_WARD_SLOTS), dtype=bool)
        for idx, wd in enumerate(wards):
            ward_mask[0, idx] = True
            wx, wy, _ = _norm_pos3(wd)
            ward_cont[0, idx] = np.array(
                [
                    1.0,
                    1.0 if wd.get("is_sentry", False) else 0.0,
                    _clip((wx - inv_x) / WORLD_SCALE, -2.0, 2.0),
                    _clip((wy - inv_y) / WORLD_SCALE, -2.0, 2.0),
                    _clip(wx / WORLD_SCALE, -1.2, 1.2),
                    _clip(wy / WORLD_SCALE, -1.2, 1.2),
                ],
                dtype=np.float32,
            )

        # ---- Invoker self features + items + orbs + spells + courier ----
        is_daytime = 1.0 if obs.get("is_daytime", True) else 0.0
        team_id = 1.0 if _si(obs.get("team_id"), 0) == 1 else 0.0
        glyph_cd = _clip(_sf(obs.get("ally_glyph_cooldown"), 0.0) / 300.0, 0.0, 1.0)
        roshan_raw = _sf(obs.get("roshan_time_since_died"), -1.0)
        roshan_dead = 1.0 if roshan_raw >= 0.0 else 0.0
        roshan_timer = _clip(max(roshan_raw, 0.0) / 660.0, 0.0, 1.5)
        aegis_uid = _si(obs.get("aegis_holder_uid"), -1)
        aegis_tok = uid_to_target_token.get(aegis_uid, -1)
        aegis_target_idx = np.array(
            [int(target_token_to_embed_idx(np.array([aegis_tok], dtype=np.int64))[0])], dtype=np.int64
        )

        inv_facing = _norm_facing_rad(inv)
        inv_hp = max(_sf(inv.get("hp"), 0.0), 0.0)
        inv_max_hp = max(_sf(inv.get("max_hp"), 1.0), 1.0)
        inv_mana = max(_sf(inv.get("mana"), 0.0), 0.0)
        inv_max_mana = max(_sf(inv.get("max_mana"), 1.0), 1.0)
        raw_as = _sf(inv.get("attack_speed"), 100.0)
        inv_as_val = raw_as * 100.0 if 0.0 < raw_as <= 10.0 else raw_as
        inv_dmg = _sf(inv.get("attack_damage"), 50.0)
        inv_armor = _sf(inv.get("armor"), 0.0)
        inv_ms = _sf(inv.get("move_speed"), 300.0)
        inv_lvl = max(_sf(inv.get("level"), 1.0), 1.0)
        inv_xp = math.log1p(max(_sf(inv.get("xp"), 0.0), 0.0)) / _LOG1P_40000
        inv_gold_int = max(_si(inv.get("gold"), 0), 0)
        inv_gold = math.log1p(float(inv_gold_int)) / _LOG1P_40000
        inv_nw = math.log1p(max(_sf(inv.get("net_worth"), inv_gold_int), 0.0)) / _LOG1P_40000
        inv_lh = math.log1p(max(_sf(inv.get("last_hits"), 0.0), 0.0)) / _LOG1P_500
        inv_dn = math.log1p(max(_sf(inv.get("denies"), 0.0), 0.0)) / _LOG1P_500
        inv_kills = _sf(inv.get("kills"), 0.0) / 30.0
        inv_deaths = _sf(inv.get("deaths"), 0.0) / 20.0
        inv_assists = _sf(inv.get("assists"), 0.0) / 30.0
        inv_is_alive = bool(inv.get("is_alive", True))
        inv_respawn = _clip(_sf(inv.get("respawn_time_sec"), 0.0) / 120.0, 0.0, 1.5)
        # Checkpoints trained on post-order state (pre_order_state=False) saw is_attacking=1 on only
        # 0.1% of Move rows (the Move had already cancelled the attack; 5.9% one row earlier), learned
        # "attacking => never move" and live stood in the wave right-clicking until dead. For those,
        # feed 0 (the value on ~90% of training rows). Pre-order checkpoints get the real flag.
        inv_atk = 1.0 if inv.get("is_attacking", False) else 0.0
        if self.zero_self_attacking:
            inv_atk = 0.0
        inv_flags = unpack_status_flags(np.array([_si(inv.get("status_flags"), 0)], dtype=np.int64))[0]

        raw_orb_lvls = inv.get("orb_levels") or [0, 0, 0]
        orb_lvls_i = tuple(max(0, min(_si(raw_orb_lvls[i] if i < len(raw_orb_lvls) else 0), 10)) for i in range(3))
        inv_orb_lvls_arr = np.array([orb_lvls_i[0], orb_lvls_i[1], orb_lvls_i[2]], dtype=np.float32) / 10.0

        raw_active_orbs = inv.get("active_orbs") or []
        inv_active_orbs = np.zeros((1, 3), dtype=np.int64)
        active_orb_count = 0
        for i in range(3):
            oidx = _resolve_orb_idx(raw_active_orbs[i]) if i < len(raw_active_orbs) else -1
            if 0 <= oidx <= 2:
                inv_active_orbs[0, i] = oidx + 1
                active_orb_count += 1

        raw_invoked = inv.get("invoked_slots") or []
        inv_invoked_slots = np.zeros((1, 2), dtype=np.int64)
        invoked_set: set[int] = set()
        for i in range(2):
            sidx = _resolve_spell_idx(raw_invoked[i]) if i < len(raw_invoked) else -1
            if 0 <= sidx <= 9:
                inv_invoked_slots[0, i] = sidx + 1
                invoked_set.add(sidx)

        invoke_cd = max(_sf(inv.get("invoke_cooldown"), 0.0), 0.0)
        invoke_cd_arr = np.array([_clip(invoke_cd / CD_SCALE, 0.0, 1.5)], dtype=np.float32)
        raw_spell_cds = inv.get("spell_cooldowns") or {}
        spell_cds = np.zeros(10, dtype=np.float32)
        if isinstance(raw_spell_cds, dict):
            for name, cd in raw_spell_cds.items():
                sidx = _resolve_spell_idx(name)
                if 0 <= sidx <= 9:
                    spell_cds[sidx] = _clip(max(_sf(cd, 0.0), 0.0) / CD_SCALE, 0.0, 2.0)
        elif isinstance(raw_spell_cds, list):
            for sidx in range(min(10, len(raw_spell_cds))):
                spell_cds[sidx] = _clip(max(_sf(raw_spell_cds[sidx], 0.0), 0.0) / CD_SCALE, 0.0, 2.0)

        cour = obs.get("courier")
        if isinstance(cour, dict) and cour.get("present", True):
            cx, cy, _ = _norm_pos3(cour)
            c_pres = 1.0
            c_rel_x = _clip((cx - inv_x) / WORLD_SCALE, -2.0, 2.0)
            c_rel_y = _clip((cy - inv_y) / WORLD_SCALE, -2.0, 2.0)
            c_alive = 1.0 if cour.get("is_alive", True) else 0.0
            c_deliv = _clip(_sf(cour.get("delivery_state"), 0.0) / 2.0, 0.0, 1.0)
        else:
            c_pres = c_rel_x = c_rel_y = c_alive = c_deliv = 0.0

        self_scalar = np.array(
            [
                game_time / TIME_SCALE,
                is_daytime,
                team_id,
                glyph_cd,
                roshan_dead,
                roshan_timer,
                _clip(inv_x / WORLD_SCALE, -1.2, 1.2),
                _clip(inv_y / WORLD_SCALE, -1.2, 1.2),
                _clip(inv_z / Z_SCALE, -1.0, 1.0),
                math.sin(inv_facing),
                math.cos(inv_facing),
                _clip(inv_hp / inv_max_hp, 0.0, 1.0),
                _clip(inv_hp / HP_MANA_SCALE, 0.0, 2.0),
                _clip(inv_max_hp / HP_MANA_SCALE, 0.0, 2.0),
                _clip(inv_mana / inv_max_mana, 0.0, 1.0),
                _clip(inv_mana / HP_MANA_SCALE, 0.0, 2.0),
                _clip(inv_max_mana / HP_MANA_SCALE, 0.0, 2.0),
                _clip(inv_as_val / 400.0, 0.0, 2.5),
                _clip(inv_dmg / 300.0, 0.0, 2.5),
                _clip(inv_armor / 30.0, -0.5, 2.0),
                _clip(inv_ms / 600.0, 0.0, 1.5),
                _clip(inv_lvl / 30.0, 0.0, 1.0),
                inv_xp,
                inv_gold,
                inv_nw,
                inv_lh,
                inv_dn,
                inv_kills,
                inv_deaths,
                inv_assists,
                1.0 if inv_is_alive else 0.0,
                inv_respawn,
                inv_atk,
                c_pres,
                c_rel_x,
                c_rel_y,
                c_alive,
                c_deliv,
            ],
            dtype=np.float32,
        )
        self_cont = np.concatenate(
            [self_scalar, inv_orb_lvls_arr, invoke_cd_arr, spell_cds, inv_flags], axis=0
        )
        self_cont = np.nan_to_num(self_cont, nan=0.0, posinf=1.0, neginf=-1.0)[None, :]  # [1, 62]

        # ---- Invoker 11 item slots ----
        inv_item_ids = np.zeros((1, NUM_INVOKER_ITEM_SLOTS), dtype=np.int64)
        inv_item_cont = np.zeros((1, NUM_INVOKER_ITEM_SLOTS, 4), dtype=np.float32)
        inv_item_mask = np.zeros((1, NUM_INVOKER_ITEM_SLOTS), dtype=bool)
        ready_items: set[int] = set()
        other_active_names: list[str] = []
        owned_item_counts: dict[str, int] = {}

        for it in inv.get("items") or []:
            if not isinstance(it, dict):
                continue
            raw_slot = _si(it.get("slot"), -1)
            if 0 <= raw_slot <= 8:
                slot_pos = raw_slot
            elif raw_slot == 15:
                slot_pos = 9
            elif raw_slot == 16:
                slot_pos = 10
            else:
                continue
            iname = str(it.get("name") or "")
            if iname:
                owned_item_counts[iname] = owned_item_counts.get(iname, 0) + 1
            cid = (
                _si(it["canonical_id"], -1)
                if "canonical_id" in it and it["canonical_id"] is not None
                else canonicalize_item_name(iname)
            )
            if cid < 0:
                continue
            cid = min(cid, 35)
            cd = max(_sf(it.get("cooldown"), 0.0), 0.0)
            charges = max(_sf(it.get("charges"), 0.0), 0.0)
            is_ready = bool(it.get("is_ready", cd <= 0.0))
            inv_item_mask[0, slot_pos] = True
            inv_item_ids[0, slot_pos] = cid + 1
            inv_item_cont[0, slot_pos] = np.array(
                [1.0, _clip(cd / CD_SCALE, 0.0, 3.0), _clip(charges / 10.0, 0.0, 3.0), 1.0 if is_ready else 0.0],
                dtype=np.float32,
            )
            # Only active slots (0..5 main, 15 TP, 16 Neutral) can actually be cast
            is_active_slot = (0 <= raw_slot <= 5) or raw_slot in (15, 16)
            mana_cost = max(_sf(it.get("mana_cost"), 0.0), 0.0)
            if is_active_slot and is_ready and mana_cost <= inv_mana:
                ready_items.add(cid)
                if cid == OTHER_ACTIVE_ITEM_ID and iname and iname not in other_active_names:
                    other_active_names.append(iname)

        # ---- Live legality metadata for Invoker spells/orbs/talents ----
        ready_spells_in = inv.get("ready_spells")
        invoked_ready_spells: set[int] = set()
        if isinstance(ready_spells_in, list):
            for rs in ready_spells_in:
                sidx = _resolve_spell_idx(rs)
                if sidx in invoked_set:
                    invoked_ready_spells.add(sidx)
        else:
            for sidx in invoked_set:
                if spell_cds[sidx] <= 0.0:
                    invoked_ready_spells.add(sidx)

        invoke_ready = bool(
            inv.get("invoke_ready", invoke_cd <= 0.05 and active_orb_count >= 3 and sum(orb_lvls_i) > 0)
        )
        ability_points = max(_si(inv.get("ability_points"), 0), 0)
        upgradable_orbs: set[int] = set()
        upgradable_invoke = False
        upgradable_talents: set[int] = set()
        talent_slot_to_name: dict[int, str] = {}

        if ability_points > 0:
            if "upgradable" in inv and isinstance(inv["upgradable"], list):
                for ab_name in inv["upgradable"]:
                    ab_s = str(ab_name)
                    if ab_s in _ORB_TO_IDX:
                        upgradable_orbs.add(_ORB_TO_IDX[ab_s])
                    elif ab_s == "invoker_invoke":
                        upgradable_invoke = True
                    elif ab_s.startswith("special_bonus_"):
                        tslot = talent_slot_from_name(ab_s)
                        upgradable_talents.add(tslot)
                        talent_slot_to_name[tslot] = ab_s
            else:
                for i in range(3):
                    if orb_lvls_i[i] < 7:
                        upgradable_orbs.add(i)

        raw_rtg = _sf(obs.get("rtg"), default_rtg)
        rtg_norm = np.array([[math.asinh(raw_rtg / RTG_SCALE)]], dtype=np.float32)

        # Pack `[1, 1, ...]` numpy -> torch tensors
        def to_t(arr: np.ndarray, *, unsqueeze_time: bool = True, dtype: torch.dtype | None = None) -> torch.Tensor:
            if unsqueeze_time:
                arr = arr[None, ...]
            t = torch.from_numpy(np.ascontiguousarray(arr))
            return t.to(dtype) if dtype is not None else t

        batch: dict[str, torch.Tensor] = {
            "rtg": torch.from_numpy(rtg_norm),
            "self_cont": to_t(self_cont),
            "inv_active_orbs": to_t(inv_active_orbs),
            "inv_invoked_slots": to_t(inv_invoked_slots),
            "inv_item_ids": to_t(inv_item_ids),
            "inv_item_cont": to_t(inv_item_cont),
            "inv_item_mask": to_t(inv_item_mask),
            "aegis_target_idx": to_t(aegis_target_idx),
            "allies_cont": to_t(allies_cont),
            "allies_hero_ids": to_t(allies_hero_ids),
            "allies_item_ids": to_t(allies_item_ids),
            "allies_mask": to_t(allies_mask),
            "enemies_cont": to_t(enemies_cont),
            "enemies_hero_ids": to_t(enemies_hero_ids),
            "enemies_item_ids": to_t(enemies_item_ids),
            "enemies_mask": to_t(enemies_mask),
            "forge_cont": to_t(forge_cont),
            "forge_mask": to_t(forge_mask),
            "ally_creeps_cont": to_t(ally_creeps_cont),
            "ally_creeps_kinds": to_t(ally_creeps_kinds),
            "ally_creeps_mask": to_t(ally_creeps_mask),
            "enemy_creeps_cont": to_t(enemy_creeps_cont),
            "enemy_creeps_kinds": to_t(enemy_creeps_kinds),
            "enemy_creeps_mask": to_t(enemy_creeps_mask),
            "ally_structs_cont": to_t(ally_structs_cont),
            "ally_structs_kinds": to_t(ally_structs_kinds),
            "ally_structs_targets": to_t(ally_structs_targets),
            "ally_structs_mask": to_t(ally_structs_mask),
            "enemy_structs_cont": to_t(enemy_structs_cont),
            "enemy_structs_kinds": to_t(enemy_structs_kinds),
            "enemy_structs_targets": to_t(enemy_structs_targets),
            "enemy_structs_mask": to_t(enemy_structs_mask),
            "proj_cont": to_t(proj_cont),
            "proj_targets": to_t(proj_targets),
            "proj_mask": to_t(proj_mask),
            "rune_cont": to_t(rune_cont),
            "rune_types": to_t(rune_types),
            "rune_mask": to_t(rune_mask),
            "ward_cont": to_t(ward_cont),
            "ward_mask": to_t(ward_mask),
        }
        hp_rates = self.hp_tracker.update(
            {
                "self_cont": self_cont, "allies_cont": allies_cont, "allies_mask": allies_mask,
                "allies_hero_ids": allies_hero_ids, "enemies_cont": enemies_cont, "enemies_mask": enemies_mask,
                "enemies_hero_ids": enemies_hero_ids, "ally_creeps_cont": ally_creeps_cont,
                "ally_creeps_mask": ally_creeps_mask, "enemy_creeps_cont": enemy_creeps_cont,
                "enemy_creeps_mask": enemy_creeps_mask, "ally_structs_cont": ally_structs_cont,
                "ally_structs_mask": ally_structs_mask, "enemy_structs_cont": enemy_structs_cont,
                "enemy_structs_mask": enemy_structs_mask,
            },
            game_time,
        )
        for key, arr in hp_rates.items():
            batch[key] = to_t(arr)

        nearest_unit_dist = math.inf
        nearest_ally_creep_dist = math.inf
        nearest_enemy_dist = math.inf
        for tok in list(present_enemy_hero_slots):
            ent = slot_to_entity[tok]
            d_ent = _dist2d(ent["x"], ent["y"], inv_x, inv_y)
            nearest_unit_dist = min(nearest_unit_dist, d_ent)
            nearest_enemy_dist = min(nearest_enemy_dist, d_ent)
        for base, count in ((ALLY_CREEP_START, len(obs.get("ally_creeps") or [])), (ENEMY_CREEP_START, len(obs.get("enemy_creeps") or []))):
            for i in range(min(count, NUM_CREEP_SLOTS)):
                ent = slot_to_entity.get(base + i)
                if ent and ent.get("is_alive", True):
                    d_ent = _dist2d(ent["x"], ent["y"], inv_x, inv_y)
                    nearest_unit_dist = min(nearest_unit_dist, d_ent)
                    if base == ALLY_CREEP_START:
                        nearest_ally_creep_dist = min(nearest_ally_creep_dist, d_ent)
                    else:
                        nearest_enemy_dist = min(nearest_enemy_dist, d_ent)

        ctx = SlotContext(
            invoker_pos=(inv_x, inv_y, inv_z),
            invoker_is_alive=inv_is_alive,
            invoker_mana=inv_mana,
            invoker_gold=inv_gold_int,
            ability_points=ability_points,
            orb_levels=orb_lvls_i,
            active_orb_count=active_orb_count,
            active_orbs=tuple(int(o) - 1 for o in inv_active_orbs[0] if o > 0),
            invoke_ready=invoke_ready,
            invoked_ready_spells=invoked_ready_spells,
            ready_items=ready_items,
            other_active_item_names=other_active_names,
            upgradable_orb_indices=upgradable_orbs,
            upgradable_invoke=upgradable_invoke,
            upgradable_talent_slots=upgradable_talents,
            talent_slot_to_name=talent_slot_to_name,
            slot_to_entity=slot_to_entity,
            present_ally_hero_slots=present_ally_hero_slots,
            present_enemy_hero_slots=present_enemy_hero_slots,
            attackable_slots=attackable_slots,
            ally_target_slots=ally_target_slots,
            enemy_target_slots=enemy_target_slots,
            present_rune_slots=present_rune_slots,
            team_id=_si(obs.get("team_id"), 0),
            game_time_sec=game_time,
            hp_ratio=_clip(inv_hp / inv_max_hp, 0.0, 1.0),
            mana_ratio=_clip(inv_mana / inv_max_mana, 0.0, 1.0),
            invoker_level=int(round(inv_lvl)),
            owned_item_counts=owned_item_counts,
            nearest_unit_dist=nearest_unit_dist,
            nearest_ally_creep_dist=nearest_ally_creep_dist,
            nearest_enemy_dist=nearest_enemy_dist,
        )
        return batch, ctx


def _legal_target_slots_for_subject(subject_id: int | None, ctx: SlotContext) -> set[int]:
    if subject_id is None:
        return set()
    in_ally = subject_id in ALLY_TARGET_SUBJECTS
    in_enemy = subject_id in ENEMY_TARGET_SUBJECTS
    slots: set[int] = set()
    if in_ally:
        slots |= ctx.ally_target_slots
    if in_enemy:
        slots |= ctx.enemy_target_slots
    # Eul's Scepter (25) can always self-cast in addition to targeting enemies
    if subject_id == ITEM_START + 25:
        slots.add(SELF_HERO_ID)
    # Boots of Travel (15) targets any alive ally unit
    if subject_id == ITEM_START + 15:
        slots |= ctx.ally_target_slots
    return slots


def _legal_subjects_for_cast_kind(cast_kind_id: int, ctx: SlotContext) -> list[int]:
    legal: list[int] = []
    # Orbs (CastNoTarget when orb level >= 1)
    if cast_kind_id == ACTION_CAST_NO_TARGET:
        for i in range(3):
            if ctx.orb_levels[i] > 0:
                legal.append(ORB_START + i)
        if ctx.invoke_ready:
            legal.append(INVOKE_ID)

    # Invoked ready spells
    for sidx in ctx.invoked_ready_spells:
        tok = SPELL_START + sidx
        if not cast_subject_allowed(cast_kind_id, tok):
            continue
        if cast_kind_id == ACTION_CAST_TARGET and not _legal_target_slots_for_subject(tok, ctx):
            continue
        legal.append(tok)

    # Ready items
    for cid in ctx.ready_items:
        tok = ITEM_START + cid
        if not cast_subject_allowed(cast_kind_id, tok):
            continue
        if cast_kind_id == ACTION_CAST_TARGET and not _legal_target_slots_for_subject(tok, ctx):
            continue
        legal.append(tok)

    return legal


def _build_legality_mask(
    fsm_state: GrammarState,
    ctx: SlotContext,
    pending_action: int | None,
    pending_subject: int | None,
    *,
    allow_buy: bool = True,
    allow_upgrade: bool = True,
    has_waited: bool = False,
    blocked_subjects: frozenset[int] = frozenset(),
) -> np.ndarray:
    """Combines GrammarFSM validity with live Dota 2 runtime legality (no dead-end branches)."""
    mask = GrammarFSM.valid_token_mask(fsm_state).copy()

    if fsm_state == GrammarState.EXPECT_ACTION_OR_WAIT:
        if has_waited:
            mask[DELAY_START : DELAY_END + 1] = False
        if not ctx.invoker_is_alive:
            # Dead Invoker can only Wait, UpgradeAbility, BuyItem, or finish phrase
            for tid in (
                ACTION_MOVE_POSITION,
                ACTION_MOVE_DIRECTION,
                ACTION_MOVE_GLOBAL,
                ACTION_ATTACK_MOVE,
                ACTION_ATTACK_TARGET,
                ACTION_CAST_NO_TARGET,
                ACTION_CAST_POSITION,
                ACTION_CAST_GLOBAL_POSITION,
                ACTION_CAST_TARGET,
                ACTION_CAST_TOGGLE,
                ACTION_STOP,
                ACTION_HOLD_POSITION,
                ACTION_PICKUP_RUNE,
            ):
                mask[tid] = False

        if not ctx.attackable_slots:
            mask[ACTION_ATTACK_TARGET] = False
        if not ctx.present_rune_slots:
            mask[ACTION_PICKUP_RUNE] = False

        for cast_id in (
            ACTION_CAST_NO_TARGET,
            ACTION_CAST_POSITION,
            ACTION_CAST_GLOBAL_POSITION,
            ACTION_CAST_TARGET,
            ACTION_CAST_TOGGLE,
        ):
            if not [s for s in _legal_subjects_for_cast_kind(cast_id, ctx) if s not in blocked_subjects]:
                mask[cast_id] = False

        if not allow_upgrade or not (
            ctx.upgradable_orb_indices or ctx.upgradable_invoke or ctx.upgradable_talent_slots
        ):
            mask[ACTION_UPGRADE_ABILITY] = False

        if not allow_buy or not any(
            cost <= ctx.invoker_gold for cid, cost in ITEM_APPROX_COST.items() if cid != OTHER_ACTIVE_ITEM_ID
        ):
            mask[ACTION_BUY_ITEM] = False
        return mask

    if fsm_state in (
        GrammarState.EXPECT_SUBJECT_DONE,
        GrammarState.EXPECT_SUBJECT_POLAR,
        GrammarState.EXPECT_SUBJECT_MINIMAP,
        GrammarState.EXPECT_SUBJECT_TARGET,
    ):
        mask[:] = False
        if pending_action == ACTION_BUY_ITEM:
            for cid, cost in ITEM_APPROX_COST.items():
                if cid != OTHER_ACTIVE_ITEM_ID and cost <= ctx.invoker_gold:
                    mask[ITEM_START + cid] = True
            return mask
        if pending_action == ACTION_UPGRADE_ABILITY:
            for i in ctx.upgradable_orb_indices:
                mask[ORB_START + i] = True
            if ctx.upgradable_invoke:
                mask[INVOKE_ID] = True
            for ts in ctx.upgradable_talent_slots:
                mask[TALENT_START + ts] = True
            return mask
        if pending_action is not None:
            for tok in _legal_subjects_for_cast_kind(pending_action, ctx):
                if tok not in blocked_subjects:
                    mask[tok] = True
            return mask
        return mask

    if fsm_state == GrammarState.EXPECT_TARGET:
        mask[:] = False
        if pending_action == ACTION_ATTACK_TARGET:
            for tok in ctx.attackable_slots:
                mask[tok] = True
        elif pending_action == ACTION_PICKUP_RUNE:
            for tok in ctx.present_rune_slots:
                mask[tok] = True
        elif pending_action == ACTION_CAST_TARGET:
            for tok in _legal_target_slots_for_subject(pending_subject, ctx):
                mask[tok] = True
        return mask

    return mask


def _redundant_orb_tokens(orbs: list[int]) -> frozenset[int]:
    """Orb token whose press would not change the ring (all three active orbs are already that orb)."""
    if len(orbs) == 3 and orbs[0] == orbs[1] == orbs[2]:
        return frozenset({ORB_START + orbs[0]})
    return frozenset()


def _subject_to_exec_info(subject_id: int, ctx: SlotContext) -> dict[str, Any]:
    if ORB_START <= subject_id <= ORB_END:
        return {"ability": ORB_ABILITY_NAMES[subject_id - ORB_START], "is_item": False, "item_aliases": []}
    if subject_id == INVOKE_ID:
        return {"ability": "invoker_invoke", "is_item": False, "item_aliases": []}
    if SPELL_START <= subject_id <= SPELL_END:
        return {
            "ability": SPELL_ABILITY_NAMES[subject_id - SPELL_START],
            "is_item": False,
            "item_aliases": [],
        }
    if ITEM_START <= subject_id <= ITEM_END:
        cid = subject_id - ITEM_START
        aliases = (
            list(ctx.other_active_item_names)
            if cid == OTHER_ACTIVE_ITEM_ID
            else list(CANONICAL_ITEM_ALIASES.get(cid, (CANONICAL_TO_ITEM_NAME[cid],)))
        )
        primary = aliases[0] if aliases else CANONICAL_TO_ITEM_NAME[cid]
        return {"ability": primary, "is_item": True, "item_aliases": aliases}
    if TALENT_START <= subject_id <= TALENT_END:
        ts = subject_id - TALENT_START
        tname = ctx.talent_slot_to_name.get(ts, TALENT_NAMES[ts])
        return {"ability": tname, "is_item": False, "item_aliases": []}
    return {"ability": "", "is_item": False, "item_aliases": []}


def _translate_phrase(token_ids: list[int], ctx: SlotContext) -> list[dict[str, Any]]:
    """Converts a valid FSM action token phrase into concrete Dota 2 Lua orders."""
    actions: list[dict[str, Any]] = []
    inv_x, inv_y, inv_z = ctx.invoker_pos
    idx = 0
    n = len(token_ids)

    while idx < n:
        tok = token_ids[idx]
        idx += 1
        if tok in (PAD_ID, BOS_ID, EOS_ID) or (DELAY_START <= tok <= DELAY_END):
            continue

        if tok in (ACTION_MOVE_POSITION, ACTION_MOVE_DIRECTION, ACTION_ATTACK_MOVE):
            if idx + 1 >= n:
                break
            ang = token_ids[idx] - POLAR_ANGLE_START
            dist = token_ids[idx + 1] - POLAR_DIST_START
            idx += 2
            dx, dy = polar_to_delta(ang, dist)
            kind = "attack_move" if tok == ACTION_ATTACK_MOVE else "move_pos"
            cmd: dict[str, Any] = {
                "type": kind,
                "x": round(inv_x + dx, 1),
                "y": round(inv_y + dy, 1),
                "z": round(inv_z, 1),
            }
            if tok == ACTION_MOVE_DIRECTION:
                cmd["directional"] = True
            actions.append(cmd)
        elif tok == ACTION_MOVE_GLOBAL:
            if idx + 1 >= n:
                break
            mx = token_ids[idx] - MINIMAP_X_START
            my = token_ids[idx + 1] - MINIMAP_Y_START
            idx += 2
            wx, wy = minimap_to_world(mx, my)
            actions.append({"type": "move_pos", "x": round(wx, 1), "y": round(wy, 1), "z": 0.0, "global": True})
        elif tok == ACTION_ATTACK_TARGET:
            if idx >= n:
                break
            tgt_tok = token_ids[idx]
            idx += 1
            ent = ctx.slot_to_entity.get(tgt_tok)
            if ent and ent.get("uid", -1) > 0:
                actions.append(
                    {
                        "type": "attack_target",
                        "uid": int(ent["uid"]),
                        "x": round(float(ent["x"]), 1),
                        "y": round(float(ent["y"]), 1),
                        "label": token_id_to_name(tgt_tok),
                    }
                )
        elif tok in (ACTION_CAST_NO_TARGET, ACTION_CAST_TOGGLE):
            if idx >= n:
                break
            subj = token_ids[idx]
            idx += 1
            info = _subject_to_exec_info(subj, ctx)
            if info["ability"]:
                actions.append({"type": "cast_no_target", **info})
        elif tok == ACTION_CAST_POSITION:
            if idx + 2 >= n:
                break
            subj = token_ids[idx]
            ang = token_ids[idx + 1] - POLAR_ANGLE_START
            dist = token_ids[idx + 2] - POLAR_DIST_START
            idx += 3
            dx, dy = polar_to_delta(ang, dist)
            info = _subject_to_exec_info(subj, ctx)
            if info["ability"]:
                actions.append(
                    {
                        "type": "cast_pos",
                        **info,
                        "x": round(inv_x + dx, 1),
                        "y": round(inv_y + dy, 1),
                        "z": round(inv_z, 1),
                    }
                )
        elif tok == ACTION_CAST_GLOBAL_POSITION:
            if idx + 2 >= n:
                break
            subj = token_ids[idx]
            mx = token_ids[idx + 1] - MINIMAP_X_START
            my = token_ids[idx + 2] - MINIMAP_Y_START
            idx += 3
            wx, wy = minimap_to_world(mx, my)
            info = _subject_to_exec_info(subj, ctx)
            if info["ability"]:
                actions.append(
                    {
                        "type": "cast_pos",
                        **info,
                        "x": round(wx, 1),
                        "y": round(wy, 1),
                        "z": 0.0,
                        "global": True,
                    }
                )
        elif tok == ACTION_CAST_TARGET:
            if idx + 1 >= n:
                break
            subj = token_ids[idx]
            tgt_tok = token_ids[idx + 1]
            idx += 2
            ent = ctx.slot_to_entity.get(tgt_tok)
            info = _subject_to_exec_info(subj, ctx)
            if info["ability"] and ent:
                actions.append(
                    {
                        "type": "cast_target",
                        **info,
                        "uid": int(ent["uid"]),
                        "x": round(float(ent["x"]), 1),
                        "y": round(float(ent["y"]), 1),
                        "label": token_id_to_name(tgt_tok),
                    }
                )
        elif tok == ACTION_BUY_ITEM:
            if idx >= n:
                break
            subj = token_ids[idx]
            idx += 1
            cid = subj - ITEM_START
            if 0 <= cid < OTHER_ACTIVE_ITEM_ID:
                actions.append({"type": "buy_item", "item": CANONICAL_TO_ITEM_NAME[cid]})
        elif tok == ACTION_UPGRADE_ABILITY:
            if idx >= n:
                break
            subj = token_ids[idx]
            idx += 1
            info = _subject_to_exec_info(subj, ctx)
            if info["ability"]:
                actions.append({"type": "upgrade_ability", "ability": info["ability"]})
        elif tok == ACTION_PICKUP_RUNE:
            if idx >= n:
                break
            tgt_tok = token_ids[idx]
            idx += 1
            ent = ctx.slot_to_entity.get(tgt_tok)
            if ent:
                actions.append(
                    {
                        "type": "pickup_rune",
                        "rune_id": ent.get("rune_id"),
                        "x": round(float(ent["x"]), 1),
                        "y": round(float(ent["y"]), 1),
                    }
                )
        elif tok == ACTION_STOP:
            actions.append({"type": "stop"})
        elif tok == ACTION_HOLD_POSITION:
            actions.append({"type": "hold"})

    return actions


_PREGAME_STARTING_ITEMS: tuple[tuple[str, int, int], ...] = (
    ("item_tango", 90, 0),
    ("item_branches", 50, 1),
    ("item_branches", 50, 2),
    ("item_circlet", 155, 1),
)
PREGAME_HANDOFF_TIMEOUT_SEC: float = 35.0
PREGAME_HANDOFF_CREEP_DIST: float = 500.0
PREGAME_HANDOFF_ENEMY_DIST: float = 1400.0
_PREGAME_STAGE_BY_TEAM: dict[int, tuple[float, float, float]] = {
    0: (-1750.0, -1600.0, 128.0),
    1: (1550.0, 1450.0, 128.0),
}


def _pick_fallback_upgrade(ctx: SlotContext) -> str | None:
    if ctx.ability_points <= 0:
        return None
    if ctx.invoker_level >= 10 and ctx.upgradable_talent_slots:
        ts = min(ctx.upgradable_talent_slots)
        return ctx.talent_slot_to_name.get(ts, TALENT_NAMES[ts])
    q, w, e = ctx.orb_levels
    if 2 in ctx.upgradable_orb_indices and (q + w + e == 0 or e < min(7, q + 2)):
        return "invoker_exort"
    if 0 in ctx.upgradable_orb_indices and q < min(7, e):
        return "invoker_quas"
    if 1 in ctx.upgradable_orb_indices and w == 0 and (q + e) >= 4:
        return "invoker_wex"
    if 2 in ctx.upgradable_orb_indices:
        return "invoker_exort"
    if 1 in ctx.upgradable_orb_indices and e >= 4:
        return "invoker_wex"
    if 0 in ctx.upgradable_orb_indices:
        return "invoker_quas"
    if 1 in ctx.upgradable_orb_indices:
        return "invoker_wex"
    if ctx.upgradable_invoke:
        return "invoker_invoke"
    if ctx.upgradable_talent_slots:
        ts = min(ctx.upgradable_talent_slots)
        return ctx.talent_slot_to_name.get(ts, TALENT_NAMES[ts])
    return None


@dataclass
class RollingStep:
    """Cached single-step representations stored inside the rolling temporal window."""

    rtg: float
    state_emb: torch.Tensor  # [D]
    act_emb: torch.Tensor  # [D]


class InvokerPolicyRunner:
    """Stateful rolling-context Decision Transformer inference engine for live Dota 2 ticks."""

    def __init__(
        self,
        model: InvokerDecisionTransformer,
        device: torch.device,
        *,
        default_rtg: float = 20.0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        wait_bias: float = 0.0,
        allow_buy: bool = True,
        allow_upgrade: bool = True,
        macro_assist: bool = True,
        causal_debias: bool = True,
        debias_angles: int = 4,
        ckpt_step: int = 0,
    ) -> None:
        self.model = model.to(device).eval()
        self.cfg: ModelConfig = model.cfg
        self.device = device
        self.default_rtg = float(default_rtg)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.wait_bias = float(wait_bias)
        self.allow_buy = allow_buy
        self.allow_upgrade = allow_upgrade
        self.macro_assist = macro_assist
        self.causal_debias = bool(causal_debias)
        self.debias_angles = max(0, int(debias_angles))  # 0 = K=1 with the real facing
        self.ckpt_step = ckpt_step

        self.encoder = LiveStateEncoder(zero_self_attacking=not getattr(self.cfg, "pre_order_state", False))
        self.history: deque[RollingStep] = deque(maxlen=self.cfg.context_len)
        self.tick_count: int = 0

        self.pregame_done: bool = False
        self.bought_stages: int = 0
        self.last_buy_assist_tick: int = -100

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str = "auto",
        default_rtg: float = 20.0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        wait_bias: float = 0.0,
        allow_buy: bool = True,
        allow_upgrade: bool = True,
        macro_assist: bool = True,
        causal_debias: bool = True,
        debias_angles: int = 4,
    ) -> InvokerPolicyRunner:
        if device == "auto":
            torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            torch_device = torch.device(device)
        ckpt = torch.load(checkpoint_path, map_location=torch_device, weights_only=False)
        cfg = ModelConfig(**ckpt["model_cfg"])
        model = InvokerDecisionTransformer(cfg)
        model.load_state_dict(ckpt["model_state"])
        return cls(
            model=model,
            device=torch_device,
            default_rtg=default_rtg,
            temperature=temperature,
            top_p=top_p,
            wait_bias=wait_bias,
            allow_buy=allow_buy,
            allow_upgrade=allow_upgrade,
            macro_assist=macro_assist,
            causal_debias=causal_debias,
            debias_angles=debias_angles,
            ckpt_step=int(ckpt.get("step", 0)),
        )

    def _reset_macro_state(self) -> None:
        self.pregame_done = False
        self.bought_stages = 0
        self.last_buy_assist_tick = -100

    def reset(self) -> None:
        self.encoder.reset()
        self.history.clear()
        self.tick_count = 0
        self._reset_macro_state()

    def _advance_build_progress(self, ctx: SlotContext) -> None:
        owned = ctx.owned_item_counts
        while self.bought_stages < len(_PREGAME_STARTING_ITEMS):
            item_name, _, req_count = _PREGAME_STARTING_ITEMS[self.bought_stages]
            if req_count == 0:
                if owned.get(item_name, 0) > 0:
                    self.bought_stages += 1
                    continue
                break
            upgraded_owned = item_name in ("item_branches", "item_circlet") and (
                owned.get("item_magic_wand", 0) > 0 or owned.get("item_magic_stick", 0) > 0
            )
            if upgraded_owned or owned.get(item_name, 0) >= req_count:
                self.bought_stages += 1
                continue
            break

    def _maybe_append_pregame_prep(self, actions: list[dict[str, Any]], ctx: SlotContext) -> None:
        if self.allow_upgrade and ctx.ability_points > 0 and sum(ctx.orb_levels) == 0:
            ab_name = _pick_fallback_upgrade(ctx)
            if ab_name:
                actions.append({"type": "upgrade_ability", "ability": ab_name})

        if self.allow_buy:
            self._advance_build_progress(ctx)
            if (
                self.bought_stages < len(_PREGAME_STARTING_ITEMS)
                and (self.tick_count - self.last_buy_assist_tick) >= 15
            ):
                item_name, cost, req_count = _PREGAME_STARTING_ITEMS[self.bought_stages]
                if ctx.invoker_gold >= cost:
                    actions.append({"type": "buy_item", "item": item_name})
                    self.last_buy_assist_tick = self.tick_count
                    if req_count == 0:
                        self.bought_stages += 1

    def _check_pregame_staging(self, ctx: SlotContext) -> tuple[str, list[dict[str, Any]]] | None:
        if not self.macro_assist or self.pregame_done or not ctx.invoker_is_alive:
            return None

        ix, iy, _ = ctx.invoker_pos
        team = 1 if ctx.team_id == 1 else 0
        sx, sy, sz = _PREGAME_STAGE_BY_TEAM[team]
        dist_stage = _dist2d(ix, iy, sx, sy)

        # Hand control to the model only once our first creep wave reaches the hero (or an enemy shows
        # up / timeout). Handing off at 0:00 at Tier-1 left the hero ~15s ahead of its creeps, a state
        # absent from human replays, and the model walked alone into the enemy tower.
        if ctx.game_time_sec >= PREGAME_HANDOFF_TIMEOUT_SEC or (
            ctx.game_time_sec >= 0.0
            and (
                ctx.nearest_ally_creep_dist <= PREGAME_HANDOFF_CREEP_DIST
                or ctx.nearest_enemy_dist <= PREGAME_HANDOFF_ENEMY_DIST
            )
        ):
            self.pregame_done = True
            return None

        actions: list[dict[str, Any]] = []
        self._maybe_append_pregame_prep(actions, ctx)
        if dist_stage > 250.0:
            actions.append({"type": "move_pos", "x": sx, "y": sy, "z": sz})
        elif not actions and ctx.game_time_sec < 0.0:
            actions.append({"type": "hold"})
        return ("pregame_mid", actions)

    def _encode_debiased_hidden(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Evaluates K=1 temporal hidden state marginalized across `debias_angles` facings."""
        n_ang = max(1, self.debias_angles)
        b_rep = {k: v.repeat((n_ang,) + (1,) * (v.ndim - 1)) for k, v in batch.items()}
        for a in range(n_ang if self.debias_angles > 0 else 0):
            ang = a * math.tau / float(n_ang)
            b_rep["self_cont"][a, 0, 9] = math.sin(ang)
            b_rep["self_cont"][a, 0, 10] = math.cos(ang)

        state_emb = self.model.spatial_encoder(b_rep)  # [n_ang, 1, D]
        rtg_emb = self.model.rtg_proj(b_rep["rtg"].unsqueeze(-1))  # [n_ang, 1, D]
        d = state_emb.shape[-1]
        act_pad = self.model.action_summary_proj(
            torch.zeros((n_ang, 1, d), dtype=state_emb.dtype, device=self.device)
        )
        t_pos = self.model.timestep_pos_emb(
            torch.zeros(1, dtype=torch.long, device=self.device)
        ).view(1, 1, d)
        stacked = torch.stack(
            [
                rtg_emb + t_pos + self.model.modality_emb.weight[0],
                state_emb + t_pos + self.model.modality_emb.weight[1],
                act_pad + t_pos + self.model.modality_emb.weight[2],
            ],
            dim=2,
        ).reshape(n_ang, 3, d)
        stacked = self.model.temporal_in_norm(stacked)
        causal_bool = self.model.temporal_causal_mask[:3, :3]
        hidden = self.model.temporal_transformer(stacked, mask=causal_bool)
        return self.model.temporal_out_norm(hidden[:, 1, :])  # [n_ang, D]

    def encode_cached_temporal_hidden(
        self, rtg_val: float, state_emb_t: torch.Tensor
    ) -> torch.Tensor:
        """Runs the causal temporal transformer reusing cached `(rtg, state_emb, act_emb)` history."""
        past = list(self.history)[-(self.cfg.context_len - 1) :]
        k_cur = len(past) + 1
        d = self.cfg.d_model

        rtg_tensor = torch.tensor(
            [[p.rtg for p in past] + [rtg_val]], dtype=torch.float32, device=self.device
        ).unsqueeze(-1)
        rtg_emb = self.model.rtg_proj(rtg_tensor)  # [1, k_cur, D]

        state_seq = torch.stack([p.state_emb for p in past] + [state_emb_t], dim=0).unsqueeze(0)
        act_pad = self.model.action_summary_proj(
            torch.zeros((1, 1, d), dtype=state_emb_t.dtype, device=self.device)
        )
        if past:
            past_acts = torch.stack([p.act_emb for p in past], dim=0).unsqueeze(0)
            act_seq = torch.cat([past_acts, act_pad], dim=1)
        else:
            act_seq = act_pad

        t_pos = self.model.timestep_pos_emb(
            torch.arange(k_cur, device=self.device)
        ).unsqueeze(0)
        rtg_tok = rtg_emb + t_pos + self.model.modality_emb.weight[0]
        state_tok = state_seq + t_pos + self.model.modality_emb.weight[1]
        act_tok = act_seq + t_pos + self.model.modality_emb.weight[2]

        stacked = torch.stack([rtg_tok, state_tok, act_tok], dim=2).reshape(1, 3 * k_cur, d)
        stacked = self.model.temporal_in_norm(stacked)
        causal_bool = self.model.temporal_causal_mask[: 3 * k_cur, : 3 * k_cur]
        hidden = self.model.temporal_transformer(stacked, mask=causal_bool)
        return self.model.temporal_out_norm(hidden[:, -2, :])  # [1, D]

    def _select_next_token(self, logits_1d: torch.Tensor, mask_np: np.ndarray) -> int:
        mask_t = torch.from_numpy(mask_np).to(device=logits_1d.device, dtype=torch.bool)
        if not bool(mask_t.any()):
            return EOS_ID
        masked = logits_1d.masked_fill(~mask_t, float("-inf"))
        if self.temperature <= 0.0:
            return int(torch.argmax(masked).item())

        scaled = masked / self.temperature
        probs = F.softmax(scaled, dim=-1)
        if 0.0 < self.top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_probs, dim=-1)
            remove = (cum - sorted_probs) > self.top_p
            remove[0] = False
            sorted_probs = sorted_probs.masked_fill(remove, 0.0)
            probs = torch.zeros_like(probs).scatter_(0, sorted_idx, sorted_probs)
            probs = probs / probs.sum().clamp(min=1e-9)
        return int(torch.multinomial(probs, num_samples=1).item())

    def _compute_action_summary_emb(self, out_tokens: list[int]) -> torch.Tensor:
        phrase = list(out_tokens[: self.cfg.max_phrase_len])
        while len(phrase) < self.cfg.max_phrase_len:
            phrase.append(PAD_ID)
        t_ids = torch.tensor([phrase], dtype=torch.long, device=self.device)
        t_mask = t_ids != PAD_ID
        pooled = self.model.token_emb(t_ids)
        m = t_mask.unsqueeze(-1).to(dtype=pooled.dtype)
        summary = (pooled * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.model.action_summary_proj(summary).squeeze(0)  # [D]

    @torch.inference_mode()
    def step(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Runs one live observation tick -> decoded token phrase + executable Lua actions."""
        prev_gt = self.encoder.last_game_time
        game_time = _sf(obs.get("game_time_sec"), 0.0)
        if prev_gt is not None and game_time < prev_gt - 10.0:
            self.history.clear()
            self.tick_count = 0
            self._reset_macro_state()

        batch_cpu, ctx = self.encoder.encode_tick(obs, default_rtg=self.default_rtg)

        pregame_hit = self._check_pregame_staging(ctx)
        if pregame_hit is not None:
            reason, m_actions = pregame_hit
            self.tick_count += 1
            return {
                "actions": m_actions,
                "phrase": [f"Assist:{reason}"],
                "tokens": [],
                "step": self.tick_count,
                "assist": reason,
            }

        batch = {k: v.to(self.device) for k, v in batch_cpu.items()}

        if self.causal_debias:
            h_cond = self._encode_debiased_hidden(batch)  # [n_ang, D]
        else:
            state_emb_t = self.model.spatial_encoder(batch).squeeze(0).squeeze(0)  # [D]
            rtg_val = float(batch["rtg"][0, 0].item())
            h_cond = self.encode_cached_temporal_hidden(rtg_val, state_emb_t)  # [1, D]

        max_new = max(1, self.cfg.max_phrase_len - 1)
        seq_in = [BOS_ID]
        out_tokens: list[int] = []
        fsm_state = GrammarState.EXPECT_ACTION_OR_WAIT
        pending_action: int | None = None
        pending_subject: int | None = None
        has_waited = False
        # Orb ring as it will be after the presses already chosen in this phrase. Replay rows show the
        # orbs *after* the press (newest orb == pressed orb 96% vs 75% one row earlier), so the model
        # learned "newest orb is E => press E" and live it spams the same orb forever. Pressing X with
        # X-X-X active does nothing, so block it.
        sim_orbs = list(ctx.active_orbs)[-3:]

        for step_pos in range(max_new):
            seq_t = torch.tensor([seq_in], dtype=torch.long, device=self.device)
            if h_cond.shape[0] > 1:
                seq_t = seq_t.expand(h_cond.shape[0], -1)
            p_len = seq_t.shape[1]
            p_pos = self.model.phrase_pos_emb(torch.arange(p_len, device=self.device)).unsqueeze(0)
            dec_in = self.model.token_emb(seq_t) + p_pos + h_cond.unsqueeze(1)
            dec_causal = self.model.decoder_causal_mask[:p_len, :p_len]
            dec_out = self.model.action_decoder(dec_in, mask=dec_causal)
            raw_logits = self.model.action_head(self.model.decoder_out_norm(dec_out[:, -1, :]))
            logits = raw_logits.mean(dim=0) if h_cond.shape[0] > 1 else raw_logits.squeeze(0)

            if step_pos == 0 and self.wait_bias != 0.0:
                logits = logits.clone()
                logits[DELAY_START : DELAY_END + 1] += self.wait_bias

            mask = _build_legality_mask(
                fsm_state,
                ctx,
                pending_action,
                pending_subject,
                allow_buy=self.allow_buy,
                allow_upgrade=self.allow_upgrade,
                has_waited=has_waited,
                blocked_subjects=_redundant_orb_tokens(sim_orbs),
            )
            if not bool(mask.any()):
                mask = GrammarFSM.valid_token_mask(fsm_state)

            tok = self._select_next_token(logits, mask)
            out_tokens.append(tok)
            if tok == EOS_ID:
                break

            next_state = GrammarFSM.advance(fsm_state, tok)
            if fsm_state == GrammarState.EXPECT_ACTION_OR_WAIT:
                if DELAY_START <= tok <= DELAY_END:
                    has_waited = True
                    pending_action = None
                    pending_subject = None
                else:
                    pending_action = tok
                    pending_subject = None
            elif fsm_state in (
                GrammarState.EXPECT_SUBJECT_DONE,
                GrammarState.EXPECT_SUBJECT_POLAR,
                GrammarState.EXPECT_SUBJECT_MINIMAP,
                GrammarState.EXPECT_SUBJECT_TARGET,
            ):
                pending_subject = tok
                if pending_action == ACTION_CAST_NO_TARGET and ORB_START <= tok <= ORB_END:
                    sim_orbs = (sim_orbs + [tok - ORB_START])[-3:]
            if next_state == GrammarState.EXPECT_ACTION_OR_WAIT:
                pending_action = None
                pending_subject = None

            fsm_state = next_state
            seq_in.append(tok)

        if not out_tokens or (fsm_state == GrammarState.EXPECT_ACTION_OR_WAIT and out_tokens[-1] != EOS_ID):
            if len(out_tokens) < self.cfg.max_phrase_len:
                out_tokens.append(EOS_ID)

        if not self.causal_debias:
            act_emb_t = self._compute_action_summary_emb(out_tokens)
            self.history.append(RollingStep(rtg=rtg_val, state_emb=state_emb_t, act_emb=act_emb_t))
        self.tick_count += 1

        actions = _translate_phrase(out_tokens, ctx)

        return {
            "actions": actions,
            "phrase": decode_phrase(out_tokens),
            "tokens": out_tokens,
            "step": self.tick_count,
            "assist": None,
        }
