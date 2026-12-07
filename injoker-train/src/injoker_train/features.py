"""Arrow/Parquet schema_version=2 reader, anti-leakage column filter, and feature normalization."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pyarrow as pa

from injoker_train.tokens import BOS_ID, EOS_ID, PAD_ID, target_token_to_embed_idx

SCHEMA_VERSION_EXPECTED: str = "2"

# Never feed reward columns back into State features.
FORBIDDEN_STATE_COLUMNS: tuple[str, ...] = (
    "step_reward",
    "reward_gold_diff_delta",
    "reward_xp_diff_delta",
    "reward_last_hit_delta",
    "reward_deny_delta",
    "reward_harass_hp_delta",
    "reward_kill_death_delta",
)

REQUIRED_PARQUET_COLUMNS: tuple[str, ...] = (
    "match_id",
    "step_idx",
    "game_time_sec",
    "is_daytime",
    "team_id",
    "ally_glyph_cooldown",
    "roshan_time_since_died",
    "aegis_holder_target_id",
    "inv_pos",
    "inv_facing_rad",
    "inv_hp",
    "inv_max_hp",
    "inv_mana",
    "inv_max_mana",
    "inv_attack_speed",
    "inv_attack_damage",
    "inv_armor",
    "inv_move_speed",
    "inv_level",
    "inv_xp",
    "inv_gold",
    "inv_net_worth",
    "inv_last_hits",
    "inv_denies",
    "inv_kills",
    "inv_deaths",
    "inv_assists",
    "inv_is_alive",
    "inv_respawn_time_sec",
    "inv_is_attacking",
    "inv_status_flags",
    "inv_orb_levels",
    "inv_active_orbs",
    "inv_invoked_slots",
    "inv_invoke_cooldown",
    "inv_spell_cooldowns",
    "inv_items_features",
    "courier_features",
    "allies_features",
    "allies_item_ids",
    "enemies_features",
    "enemies_item_ids",
    "forge_spirits_features",
    "ally_creeps_features",
    "enemy_creeps_features",
    "ally_structures_features",
    "enemy_structures_features",
    "projectiles_features",
    "runes_features",
    "ally_wards_features",
    "action_token_ids",
    "return_to_go",
)

HERO_VOCAB_SIZE: int = 160
ITEM_EMBED_VOCAB_SIZE: int = 37  # 0 = empty, 1..=36 = CanonicalItem(0..=35)
ORB_EMBED_VOCAB_SIZE: int = 4  # 0 = empty(-1), 1..=3 = Quas/Wex/Exort
SPELL_EMBED_VOCAB_SIZE: int = 11  # 0 = empty(-1), 1..=10 = InvokerSpell(0..=9)
CREEP_KIND_VOCAB_SIZE: int = 7  # 0 = empty, 1..=6 = CreepKind(0..=5)
STRUCT_KIND_VOCAB_SIZE: int = 5  # 0 = empty, 1..=4 = StructureKind(0..=3)
RUNE_TYPE_VOCAB_SIZE: int = 12  # 0 = empty, 1..=11 = RuneType(0..=10)

NUM_STATUS_FLAG_BITS: int = 10
NUM_ALLY_HERO_SLOTS: int = 4
NUM_ENEMY_HERO_SLOTS: int = 5
NUM_INVOKER_ITEM_SLOTS: int = 11
NUM_PUBLIC_ITEM_SLOTS: int = 6
NUM_FORGE_SPIRIT_SLOTS: int = 2
NUM_CREEP_SLOTS: int = 16
NUM_STRUCTURE_SLOTS: int = 4
NUM_PROJECTILE_SLOTS: int = 12
NUM_RUNE_SLOTS: int = 2
NUM_WARD_SLOTS: int = 6

# Scaling constants matching Dota 2 world coordinates & gameplay limits
WORLD_SCALE: float = 8192.0
REL_SCALE: float = 4096.0
Z_SCALE: float = 1024.0
HP_MANA_SCALE: float = 4000.0
CD_SCALE: float = 60.0
TIME_SCALE: float = 3600.0
RTG_SCALE: float = 25.0
MAX_ACTION_PHRASE_LEN: int = 8

_LOG1P_5000 = float(np.log1p(5000.0))
_LOG1P_40000 = float(np.log1p(40000.0))
_LOG1P_600 = float(np.log1p(600.0))
_LOG1P_500 = float(np.log1p(500.0))


@dataclass(frozen=True)
class FeatureDims:
    """Exact normalized feature widths consumed by `SpatialEntityEncoder`."""

    self_cont: int = 62
    inv_item_cont: int = 4
    ally_cont: int = 24
    enemy_cont: int = 29
    forge_cont: int = 9
    creep_cont: int = 9
    struct_cont: int = 10
    proj_cont: int = 8
    rune_cont: int = 6
    ward_cont: int = 6


FEATURE_DIMS = FeatureDims()


@dataclass
class EncodedTableBatch:
    """Numpy arrays extracted from a Parquet table, ready to slice by match_id."""

    match_id: np.ndarray
    step_idx: np.ndarray
    rtg: np.ndarray

    self_cont: np.ndarray
    inv_active_orbs: np.ndarray
    inv_invoked_slots: np.ndarray
    inv_item_ids: np.ndarray
    inv_item_cont: np.ndarray
    inv_item_mask: np.ndarray
    aegis_target_idx: np.ndarray

    allies_cont: np.ndarray
    allies_hero_ids: np.ndarray
    allies_item_ids: np.ndarray
    allies_mask: np.ndarray

    enemies_cont: np.ndarray
    enemies_hero_ids: np.ndarray
    enemies_item_ids: np.ndarray
    enemies_mask: np.ndarray

    forge_cont: np.ndarray
    forge_mask: np.ndarray

    ally_creeps_cont: np.ndarray
    ally_creeps_kinds: np.ndarray
    ally_creeps_mask: np.ndarray

    enemy_creeps_cont: np.ndarray
    enemy_creeps_kinds: np.ndarray
    enemy_creeps_mask: np.ndarray

    ally_structs_cont: np.ndarray
    ally_structs_kinds: np.ndarray
    ally_structs_targets: np.ndarray
    ally_structs_mask: np.ndarray

    enemy_structs_cont: np.ndarray
    enemy_structs_kinds: np.ndarray
    enemy_structs_targets: np.ndarray
    enemy_structs_mask: np.ndarray

    proj_cont: np.ndarray
    proj_targets: np.ndarray
    proj_mask: np.ndarray

    rune_cont: np.ndarray
    rune_types: np.ndarray
    rune_mask: np.ndarray

    ward_cont: np.ndarray
    ward_mask: np.ndarray

    action_in: np.ndarray
    action_target: np.ndarray

    # HP-trend features (see hp_rate.py), float16 [N, slots]
    self_hp_rate: np.ndarray
    allies_hp_rate: np.ndarray
    enemies_hp_rate: np.ndarray
    ally_creeps_hp_rate: np.ndarray
    enemy_creeps_hp_rate: np.ndarray
    ally_structs_hp_rate: np.ndarray
    enemy_structs_hp_rate: np.ndarray


def unpack_status_flags(bits: np.ndarray) -> np.ndarray:
    """Unpacks `StatusFlags` (10 low bits) into `[..., 10]` float32 indicators."""
    arr = np.asarray(bits, dtype=np.int64)
    shifts = np.arange(NUM_STATUS_FLAG_BITS, dtype=np.int64)
    unpacked = ((arr[..., None] >> shifts) & 1).astype(np.float32)
    return unpacked


def _sanitize_float(arr: np.ndarray, scale: float = 1.0) -> np.ndarray:
    clean = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=scale, neginf=-scale)
    if scale != 1.0:
        clean = clean / np.float32(scale)
    return clean


def _scalar_col(table: pa.Table, name: str, dtype: np.dtype) -> np.ndarray:
    arr = table.column(name).combine_chunks()
    return np.asarray(arr.to_numpy(zero_copy_only=False), dtype=dtype)


def _fixed_list_col(
    table: pa.Table,
    name: str,
    shape: tuple[int, ...],
    dtype: np.dtype,
) -> np.ndarray:
    arr = table.column(name).combine_chunks()
    assert isinstance(arr, pa.FixedSizeListArray), f"Expected FixedSizeListArray for {name}"
    flat = np.asarray(arr.values.to_numpy(zero_copy_only=False), dtype=dtype)
    return flat.reshape((len(table), *shape))


def _encode_action_phrases(
    table: pa.Table, max_phrase_len: int = MAX_ACTION_PHRASE_LEN
) -> tuple[np.ndarray, np.ndarray]:
    """Pads variable `action_token_ids` lists into `(action_in, action_target)` `[N, L]`."""
    n = len(table)
    action_in = np.full((n, max_phrase_len), PAD_ID, dtype=np.int16)
    action_target = np.full((n, max_phrase_len), PAD_ID, dtype=np.int16)
    if n == 0:
        return action_in, action_target

    col = table.column("action_token_ids").combine_chunks()
    offsets = np.asarray(col.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
    values = np.asarray(col.values.to_numpy(zero_copy_only=False), dtype=np.int16)

    max_tokens = max_phrase_len - 1
    starts = offsets[:-1]
    lengths = np.clip(offsets[1:] - starts, 0, max_tokens)

    action_in[:, 0] = BOS_ID
    action_target[np.arange(n), lengths] = EOS_ID

    for k in range(max_tokens):
        mask = lengths > k
        if not np.any(mask):
            break
        toks = values[starts[mask] + k]
        action_in[mask, 1 + k] = toks
        action_target[mask, k] = toks

    return action_in, action_target


def _encode_public_item_ids(raw_ids: np.ndarray, present_mask: np.ndarray) -> np.ndarray:
    out = np.where(raw_ids >= 0, raw_ids + 1, 0)
    out = np.clip(out, 0, ITEM_EMBED_VOCAB_SIZE - 1).astype(np.uint8)
    out[~present_mask] = 0
    return out


def _encode_creeps(
    raw: np.ndarray, inv_xy: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    present = raw[..., 0] > 0.5
    kind_raw = np.rint(raw[..., 1]).astype(np.int64)
    kinds = np.where(present, np.clip(kind_raw, 0, 5) + 1, 0).astype(np.uint8)

    x = raw[..., 2]
    y = raw[..., 3]
    z = raw[..., 4]
    hp = np.clip(raw[..., 5], 0.0, 20000.0)
    max_hp = np.maximum(raw[..., 6], 1.0)
    hp_ratio = np.clip(hp / max_hp, 0.0, 1.0)
    is_atk = (raw[..., 7] > 0.5).astype(np.float32)

    cont = np.stack(
        [
            present.astype(np.float32),
            np.clip((x - inv_xy[:, None, 0]) / REL_SCALE, -2.0, 2.0),
            np.clip((y - inv_xy[:, None, 1]) / REL_SCALE, -2.0, 2.0),
            np.clip(x / WORLD_SCALE, -1.2, 1.2),
            np.clip(y / WORLD_SCALE, -1.2, 1.2),
            np.clip(z / Z_SCALE, -1.0, 1.0),
            hp_ratio,
            np.clip(np.log1p(hp) / _LOG1P_5000, 0.0, 1.5),
            is_atk,
        ],
        axis=-1,
    ).astype(np.float32)
    cont = np.nan_to_num(cont, nan=0.0, posinf=1.0, neginf=-1.0)
    cont *= present[..., None].astype(np.float32)
    return cont.astype(np.float16), kinds, present


def _encode_structures(
    raw: np.ndarray, inv_xy: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # [present, kind(0..3), tier, x, y, z, hp_ratio, is_alive, target_ref]
    present = raw[..., 0] > 0.5
    kind_raw = np.rint(raw[..., 1]).astype(np.int64)
    kinds = np.where(present, np.clip(kind_raw, 0, 3) + 1, 0).astype(np.uint8)

    tier = np.clip(raw[..., 2], 0.0, 4.0) / 4.0
    x = raw[..., 3]
    y = raw[..., 4]
    z = raw[..., 5]
    hp_ratio = np.clip(raw[..., 6], 0.0, 1.0)
    is_alive = (raw[..., 7] > 0.5).astype(np.float32)
    targets = target_token_to_embed_idx(np.rint(raw[..., 8]).astype(np.int64)).astype(np.uint8)
    targets[~present] = 0
    has_target = (targets > 0).astype(np.float32)

    cont = np.stack(
        [
            present.astype(np.float32),
            tier,
            np.clip((x - inv_xy[:, None, 0]) / REL_SCALE, -2.5, 2.5),
            np.clip((y - inv_xy[:, None, 1]) / REL_SCALE, -2.5, 2.5),
            np.clip(x / WORLD_SCALE, -1.2, 1.2),
            np.clip(y / WORLD_SCALE, -1.2, 1.2),
            np.clip(z / Z_SCALE, -1.0, 1.0),
            hp_ratio,
            is_alive,
            has_target,
        ],
        axis=-1,
    ).astype(np.float32)
    cont = np.nan_to_num(cont, nan=0.0, posinf=1.0, neginf=-1.0)
    cont *= present[..., None].astype(np.float32)
    return cont.astype(np.float16), kinds, targets, present


def validate_parquet_schema(table: pa.Table) -> None:
    """Ensures loaded Parquet shard matches `schema_version = 2` and excludes reward leakage."""
    cols = set(table.column_names)
    leaked = cols.intersection(FORBIDDEN_STATE_COLUMNS)
    if leaked:
        raise ValueError(f"Forbidden reward columns must not be loaded into training inputs: {leaked}")

    meta = table.schema.metadata or {}
    version = meta.get(b"injoker.schema_version")
    if version is not None and version.decode("utf-8", errors="ignore") != SCHEMA_VERSION_EXPECTED:
        raise ValueError(
            f"Expected schema_version={SCHEMA_VERSION_EXPECTED}, got {version!r}"
        )


def encode_table_features(
    table: pa.Table, max_phrase_len: int = MAX_ACTION_PHRASE_LEN
) -> EncodedTableBatch:
    """Converts a `schema_version = 2` PyArrow Table into normalized numpy tensors."""
    validate_parquet_schema(table)

    match_id = _scalar_col(table, "match_id", np.uint64)
    step_idx = _scalar_col(table, "step_idx", np.uint32)
    raw_rtg = _sanitize_float(_scalar_col(table, "return_to_go", np.float32))
    rtg = np.arcsinh(raw_rtg / np.float32(RTG_SCALE)).astype(np.float32)

    game_time = _sanitize_float(_scalar_col(table, "game_time_sec", np.float32), TIME_SCALE)
    is_daytime = _scalar_col(table, "is_daytime", np.float32)
    team_id = _scalar_col(table, "team_id", np.float32)
    glyph_cd = np.clip(_sanitize_float(_scalar_col(table, "ally_glyph_cooldown", np.float32), 300.0), 0.0, 1.0)
    roshan_raw = _sanitize_float(_scalar_col(table, "roshan_time_since_died", np.float32))
    roshan_dead = (roshan_raw >= 0.0).astype(np.float32)
    roshan_timer = np.clip(np.maximum(roshan_raw, 0.0) / 660.0, 0.0, 1.5).astype(np.float32)
    aegis_target_idx = target_token_to_embed_idx(
        _scalar_col(table, "aegis_holder_target_id", np.int64)
    ).astype(np.uint8)

    inv_pos = _sanitize_float(_fixed_list_col(table, "inv_pos", (3,), np.float32))
    inv_xy = inv_pos[:, :2]
    inv_facing = _sanitize_float(_scalar_col(table, "inv_facing_rad", np.float32))

    inv_hp = _sanitize_float(_scalar_col(table, "inv_hp", np.float32))
    inv_max_hp = np.maximum(_sanitize_float(_scalar_col(table, "inv_max_hp", np.float32)), 1.0)
    inv_mana = _sanitize_float(_scalar_col(table, "inv_mana", np.float32))
    inv_max_mana = np.maximum(_sanitize_float(_scalar_col(table, "inv_max_mana", np.float32)), 1.0)
    inv_as = _sanitize_float(_scalar_col(table, "inv_attack_speed", np.float32), 400.0)
    inv_dmg = _sanitize_float(_scalar_col(table, "inv_attack_damage", np.float32), 300.0)
    inv_armor = _sanitize_float(_scalar_col(table, "inv_armor", np.float32), 30.0)
    inv_ms = _sanitize_float(_scalar_col(table, "inv_move_speed", np.float32), 600.0)
    inv_lvl = _sanitize_float(_scalar_col(table, "inv_level", np.float32), 30.0)
    inv_xp = np.log1p(np.maximum(_sanitize_float(_scalar_col(table, "inv_xp", np.float32)), 0.0)) / _LOG1P_40000
    inv_gold = np.log1p(np.maximum(_sanitize_float(_scalar_col(table, "inv_gold", np.float32)), 0.0)) / _LOG1P_40000
    inv_nw = np.log1p(np.maximum(_sanitize_float(_scalar_col(table, "inv_net_worth", np.float32)), 0.0)) / _LOG1P_40000
    inv_lh = np.log1p(np.maximum(_sanitize_float(_scalar_col(table, "inv_last_hits", np.float32)), 0.0)) / _LOG1P_500
    inv_dn = np.log1p(np.maximum(_sanitize_float(_scalar_col(table, "inv_denies", np.float32)), 0.0)) / _LOG1P_500
    inv_kills = _sanitize_float(_scalar_col(table, "inv_kills", np.float32), 30.0)
    inv_deaths = _sanitize_float(_scalar_col(table, "inv_deaths", np.float32), 20.0)
    inv_assists = _sanitize_float(_scalar_col(table, "inv_assists", np.float32), 30.0)
    inv_alive = _scalar_col(table, "inv_is_alive", np.float32)
    inv_respawn = np.clip(_sanitize_float(_scalar_col(table, "inv_respawn_time_sec", np.float32), 120.0), 0.0, 1.5)
    inv_atk = _scalar_col(table, "inv_is_attacking", np.float32)
    inv_flags = unpack_status_flags(_scalar_col(table, "inv_status_flags", np.int64))

    inv_orb_levels = _fixed_list_col(table, "inv_orb_levels", (3,), np.float32) / 10.0
    raw_orbs = _fixed_list_col(table, "inv_active_orbs", (3,), np.int64)
    inv_active_orbs = np.where(raw_orbs >= 0, np.clip(raw_orbs, 0, 2) + 1, 0).astype(np.uint8)
    raw_slots = _fixed_list_col(table, "inv_invoked_slots", (2,), np.int64)
    inv_invoked_slots = np.where(raw_slots >= 0, np.clip(raw_slots, 0, 9) + 1, 0).astype(np.uint8)
    inv_invoke_cd = np.clip(_sanitize_float(_scalar_col(table, "inv_invoke_cooldown", np.float32), CD_SCALE), 0.0, 1.5)[:, None]
    inv_spell_cds = np.clip(_sanitize_float(_fixed_list_col(table, "inv_spell_cooldowns", (10,), np.float32), CD_SCALE), 0.0, 2.0)

    courier_raw = _sanitize_float(_fixed_list_col(table, "courier_features", (6,), np.float32))
    c_pres = (courier_raw[:, 0] > 0.5).astype(np.float32)
    c_rel_x = np.clip((courier_raw[:, 1] - inv_xy[:, 0]) / WORLD_SCALE, -2.0, 2.0) * c_pres
    c_rel_y = np.clip((courier_raw[:, 2] - inv_xy[:, 1]) / WORLD_SCALE, -2.0, 2.0) * c_pres
    c_alive = (courier_raw[:, 4] > 0.5).astype(np.float32) * c_pres
    c_deliv = np.clip(courier_raw[:, 5] / 2.0, 0.0, 1.0) * c_pres

    self_scalar_block = np.stack(
        [
            game_time,
            is_daytime,
            team_id,
            glyph_cd,
            roshan_dead,
            roshan_timer,
            np.clip(inv_pos[:, 0] / WORLD_SCALE, -1.2, 1.2),
            np.clip(inv_pos[:, 1] / WORLD_SCALE, -1.2, 1.2),
            np.clip(inv_pos[:, 2] / Z_SCALE, -1.0, 1.0),
            np.sin(inv_facing),
            np.cos(inv_facing),
            np.clip(inv_hp / inv_max_hp, 0.0, 1.0),
            np.clip(inv_hp / HP_MANA_SCALE, 0.0, 2.0),
            np.clip(inv_max_hp / HP_MANA_SCALE, 0.0, 2.0),
            np.clip(inv_mana / inv_max_mana, 0.0, 1.0),
            np.clip(inv_mana / HP_MANA_SCALE, 0.0, 2.0),
            np.clip(inv_max_mana / HP_MANA_SCALE, 0.0, 2.0),
            np.clip(inv_as, 0.0, 2.5),
            np.clip(inv_dmg, 0.0, 2.5),
            np.clip(inv_armor, -0.5, 2.0),
            np.clip(inv_ms, 0.0, 1.5),
            np.clip(inv_lvl, 0.0, 1.0),
            inv_xp,
            inv_gold,
            inv_nw,
            inv_lh,
            inv_dn,
            inv_kills,
            inv_deaths,
            inv_assists,
            inv_alive,
            inv_respawn,
            inv_atk,
            c_pres,
            c_rel_x,
            c_rel_y,
            c_alive,
            c_deliv,
        ],
        axis=-1,
    ).astype(np.float32)

    # 38 + 3 (orb levels) + 1 (invoke cd) + 10 (spell cds) - 2... check exact count:
    # Let's concatenate and store exact shape = 38 + 3 + 1 + 10 + 10 = 62? Wait: verify against FeatureDims!
    self_cont = np.concatenate(
        [self_scalar_block, inv_orb_levels, inv_invoke_cd, inv_spell_cds, inv_flags],
        axis=-1,
    ).astype(np.float32)
    self_cont = np.nan_to_num(self_cont, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float16)

    # Invoker items [N, 11, 5] -> [present, item_id, cd, charges, ready]
    inv_items_raw = _sanitize_float(_fixed_list_col(table, "inv_items_features", (NUM_INVOKER_ITEM_SLOTS, 5), np.float32))
    inv_item_mask = inv_items_raw[..., 0] > 0.5
    inv_item_raw_ids = np.rint(inv_items_raw[..., 1]).astype(np.int64)
    inv_item_ids = np.where(inv_item_mask, np.clip(inv_item_raw_ids, 0, 35) + 1, 0).astype(np.uint8)
    inv_item_cont = np.stack(
        [
            inv_item_mask.astype(np.float32),
            np.clip(inv_items_raw[..., 2] / CD_SCALE, 0.0, 3.0),
            np.clip(inv_items_raw[..., 3] / 10.0, 0.0, 3.0),
            (inv_items_raw[..., 4] > 0.5).astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32)
    inv_item_cont *= inv_item_mask[..., None].astype(np.float32)
    inv_item_cont = inv_item_cont.astype(np.float16)

    # Allies [N, 4, 13]: [present, hero_id, x, y, z, facing, hp_ratio, mana_ratio, lvl, alive, ult_cd, tp_cd, status_flags]
    allies_raw = _sanitize_float(_fixed_list_col(table, "allies_features", (NUM_ALLY_HERO_SLOTS, 13), np.float32))
    allies_mask = allies_raw[..., 0] > 0.5
    allies_hero_ids = np.where(
        allies_mask, np.clip(np.rint(allies_raw[..., 1]).astype(np.int64), 0, HERO_VOCAB_SIZE - 1), 0
    ).astype(np.int16)
    allies_flags = unpack_status_flags(np.rint(allies_raw[..., 12]).astype(np.int64))
    allies_cont = np.concatenate(
        [
            np.stack(
                [
                    allies_mask.astype(np.float32),
                    np.clip((allies_raw[..., 2] - inv_xy[:, None, 0]) / REL_SCALE, -3.0, 3.0),
                    np.clip((allies_raw[..., 3] - inv_xy[:, None, 1]) / REL_SCALE, -3.0, 3.0),
                    np.clip(allies_raw[..., 2] / WORLD_SCALE, -1.2, 1.2),
                    np.clip(allies_raw[..., 3] / WORLD_SCALE, -1.2, 1.2),
                    np.clip(allies_raw[..., 4] / Z_SCALE, -1.0, 1.0),
                    np.sin(allies_raw[..., 5]),
                    np.cos(allies_raw[..., 5]),
                    np.clip(allies_raw[..., 6], 0.0, 1.0),
                    np.clip(allies_raw[..., 7], 0.0, 1.0),
                    np.clip(allies_raw[..., 8] / 30.0, 0.0, 1.0),
                    (allies_raw[..., 9] > 0.5).astype(np.float32),
                    np.clip(allies_raw[..., 10] / CD_SCALE, 0.0, 4.0),
                    np.clip(allies_raw[..., 11] / CD_SCALE, 0.0, 2.0),
                ],
                axis=-1,
            ),
            allies_flags,
        ],
        axis=-1,
    ).astype(np.float32)
    allies_cont = np.nan_to_num(allies_cont, nan=0.0, posinf=1.0, neginf=-1.0)
    allies_cont *= allies_mask[..., None].astype(np.float32)
    allies_cont = allies_cont.astype(np.float16)
    allies_item_ids = _encode_public_item_ids(
        _fixed_list_col(table, "allies_item_ids", (NUM_ALLY_HERO_SLOTS, NUM_PUBLIC_ITEM_SLOTS), np.int64),
        allies_mask,
    )

    # Enemies [N, 5, 18]: [present, hero_id, visible, fog_s, x, y, z, facing, hp_ratio, mana_ratio, atk_dmg, ms, lvl, alive, max_hp, armor, is_attacking, status_flags]
    enemies_raw = _sanitize_float(_fixed_list_col(table, "enemies_features", (NUM_ENEMY_HERO_SLOTS, 18), np.float32))
    enemies_mask = enemies_raw[..., 0] > 0.5
    enemies_hero_ids = np.where(
        enemies_mask, np.clip(np.rint(enemies_raw[..., 1]).astype(np.int64), 0, HERO_VOCAB_SIZE - 1), 0
    ).astype(np.int16)
    enemies_flags = unpack_status_flags(np.rint(enemies_raw[..., 17]).astype(np.int64))
    enemies_cont = np.concatenate(
        [
            np.stack(
                [
                    enemies_mask.astype(np.float32),
                    (enemies_raw[..., 2] > 0.5).astype(np.float32),
                    np.log1p(np.clip(enemies_raw[..., 3], 0.0, 600.0)) / _LOG1P_600,
                    np.clip((enemies_raw[..., 4] - inv_xy[:, None, 0]) / REL_SCALE, -3.0, 3.0),
                    np.clip((enemies_raw[..., 5] - inv_xy[:, None, 1]) / REL_SCALE, -3.0, 3.0),
                    np.clip(enemies_raw[..., 4] / WORLD_SCALE, -1.2, 1.2),
                    np.clip(enemies_raw[..., 5] / WORLD_SCALE, -1.2, 1.2),
                    np.clip(enemies_raw[..., 6] / Z_SCALE, -1.0, 1.0),
                    np.sin(enemies_raw[..., 7]),
                    np.cos(enemies_raw[..., 7]),
                    np.clip(enemies_raw[..., 8], 0.0, 1.0),
                    np.clip(enemies_raw[..., 9], 0.0, 1.0),
                    np.clip(enemies_raw[..., 10] / 300.0, 0.0, 2.5),
                    np.clip(enemies_raw[..., 11] / 600.0, 0.0, 1.5),
                    np.clip(enemies_raw[..., 12] / 30.0, 0.0, 1.0),
                    (enemies_raw[..., 13] > 0.5).astype(np.float32),
                    np.clip(enemies_raw[..., 14] / HP_MANA_SCALE, 0.0, 2.0),
                    np.clip(enemies_raw[..., 15] / 30.0, -0.5, 2.0),
                    (enemies_raw[..., 16] > 0.5).astype(np.float32),
                ],
                axis=-1,
            ),
            enemies_flags,
        ],
        axis=-1,
    ).astype(np.float32)
    enemies_cont = np.nan_to_num(enemies_cont, nan=0.0, posinf=1.0, neginf=-1.0)
    enemies_cont *= enemies_mask[..., None].astype(np.float32)
    enemies_cont = enemies_cont.astype(np.float16)
    enemies_item_ids = _encode_public_item_ids(
        _fixed_list_col(table, "enemies_item_ids", (NUM_ENEMY_HERO_SLOTS, NUM_PUBLIC_ITEM_SLOTS), np.int64),
        enemies_mask,
    )

    # Forge Spirits [N, 2, 7]: [present, x, y, z, hp, max_hp, is_attacking]
    forge_raw = _sanitize_float(_fixed_list_col(table, "forge_spirits_features", (NUM_FORGE_SPIRIT_SLOTS, 7), np.float32))
    forge_mask = forge_raw[..., 0] > 0.5
    forge_hp = np.clip(forge_raw[..., 4], 0.0, 5000.0)
    forge_max_hp = np.maximum(forge_raw[..., 5], 1.0)
    forge_cont = np.stack(
        [
            forge_mask.astype(np.float32),
            np.clip((forge_raw[..., 1] - inv_xy[:, None, 0]) / REL_SCALE, -2.0, 2.0),
            np.clip((forge_raw[..., 2] - inv_xy[:, None, 1]) / REL_SCALE, -2.0, 2.0),
            np.clip(forge_raw[..., 1] / WORLD_SCALE, -1.2, 1.2),
            np.clip(forge_raw[..., 2] / WORLD_SCALE, -1.2, 1.2),
            np.clip(forge_raw[..., 3] / Z_SCALE, -1.0, 1.0),
            np.clip(forge_hp / forge_max_hp, 0.0, 1.0),
            np.clip(forge_hp / 1000.0, 0.0, 2.0),
            (forge_raw[..., 6] > 0.5).astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32)
    forge_cont = np.nan_to_num(forge_cont, nan=0.0, posinf=1.0, neginf=-1.0)
    forge_cont *= forge_mask[..., None].astype(np.float32)
    forge_cont = forge_cont.astype(np.float16)

    ally_creeps_cont, ally_creeps_kinds, ally_creeps_mask = _encode_creeps(
        _sanitize_float(_fixed_list_col(table, "ally_creeps_features", (NUM_CREEP_SLOTS, 8), np.float32)),
        inv_xy,
    )
    enemy_creeps_cont, enemy_creeps_kinds, enemy_creeps_mask = _encode_creeps(
        _sanitize_float(_fixed_list_col(table, "enemy_creeps_features", (NUM_CREEP_SLOTS, 8), np.float32)),
        inv_xy,
    )
    ally_structs_cont, ally_structs_kinds, ally_structs_targets, ally_structs_mask = _encode_structures(
        _sanitize_float(_fixed_list_col(table, "ally_structures_features", (NUM_STRUCTURE_SLOTS, 9), np.float32)),
        inv_xy,
    )
    enemy_structs_cont, enemy_structs_kinds, enemy_structs_targets, enemy_structs_mask = _encode_structures(
        _sanitize_float(_fixed_list_col(table, "enemy_structures_features", (NUM_STRUCTURE_SLOTS, 9), np.float32)),
        inv_xy,
    )

    # Projectiles [N, 12, 7]: [present, is_ally, x, y, z, move_speed, target_ref]
    proj_raw = _sanitize_float(_fixed_list_col(table, "projectiles_features", (NUM_PROJECTILE_SLOTS, 7), np.float32))
    proj_mask = proj_raw[..., 0] > 0.5
    proj_targets = target_token_to_embed_idx(np.rint(proj_raw[..., 6]).astype(np.int64)).astype(np.uint8)
    proj_targets[~proj_mask] = 0
    proj_cont = np.stack(
        [
            proj_mask.astype(np.float32),
            (proj_raw[..., 1] > 0.5).astype(np.float32),
            np.clip((proj_raw[..., 2] - inv_xy[:, None, 0]) / REL_SCALE, -2.0, 2.0),
            np.clip((proj_raw[..., 3] - inv_xy[:, None, 1]) / REL_SCALE, -2.0, 2.0),
            np.clip(proj_raw[..., 2] / WORLD_SCALE, -1.2, 1.2),
            np.clip(proj_raw[..., 3] / WORLD_SCALE, -1.2, 1.2),
            np.clip(proj_raw[..., 4] / Z_SCALE, -1.0, 1.0),
            np.clip(proj_raw[..., 5] / 2000.0, 0.0, 2.0),
        ],
        axis=-1,
    ).astype(np.float32)
    proj_cont = np.nan_to_num(proj_cont, nan=0.0, posinf=1.0, neginf=-1.0)
    proj_cont *= proj_mask[..., None].astype(np.float32)
    proj_cont = proj_cont.astype(np.float16)

    # Runes [N, 2, 5]: [present, rune_type, x, y, z]
    rune_raw = _sanitize_float(_fixed_list_col(table, "runes_features", (NUM_RUNE_SLOTS, 5), np.float32))
    rune_mask = rune_raw[..., 0] > 0.5
    rune_types = np.where(
        rune_mask, np.clip(np.rint(rune_raw[..., 1]).astype(np.int64), 0, 10) + 1, 0
    ).astype(np.uint8)
    rune_cont = np.stack(
        [
            rune_mask.astype(np.float32),
            np.clip((rune_raw[..., 2] - inv_xy[:, None, 0]) / REL_SCALE, -2.5, 2.5),
            np.clip((rune_raw[..., 3] - inv_xy[:, None, 1]) / REL_SCALE, -2.5, 2.5),
            np.clip(rune_raw[..., 2] / WORLD_SCALE, -1.2, 1.2),
            np.clip(rune_raw[..., 3] / WORLD_SCALE, -1.2, 1.2),
            np.clip(rune_raw[..., 4] / Z_SCALE, -1.0, 1.0),
        ],
        axis=-1,
    ).astype(np.float32)
    rune_cont = np.nan_to_num(rune_cont, nan=0.0, posinf=1.0, neginf=-1.0)
    rune_cont *= rune_mask[..., None].astype(np.float32)
    rune_cont = rune_cont.astype(np.float16)

    # Ally wards [N, 6, 5]: [present, is_sentry, x, y, z]
    ward_raw = _sanitize_float(_fixed_list_col(table, "ally_wards_features", (NUM_WARD_SLOTS, 5), np.float32))
    ward_mask = ward_raw[..., 0] > 0.5
    ward_cont = np.stack(
        [
            ward_mask.astype(np.float32),
            (ward_raw[..., 1] > 0.5).astype(np.float32),
            np.clip((ward_raw[..., 2] - inv_xy[:, None, 0]) / WORLD_SCALE, -2.0, 2.0),
            np.clip((ward_raw[..., 3] - inv_xy[:, None, 1]) / WORLD_SCALE, -2.0, 2.0),
            np.clip(ward_raw[..., 2] / WORLD_SCALE, -1.2, 1.2),
            np.clip(ward_raw[..., 3] / WORLD_SCALE, -1.2, 1.2),
        ],
        axis=-1,
    ).astype(np.float32)
    ward_cont = np.nan_to_num(ward_cont, nan=0.0, posinf=1.0, neginf=-1.0)
    ward_cont *= ward_mask[..., None].astype(np.float32)
    ward_cont = ward_cont.astype(np.float16)

    action_in, action_target = _encode_action_phrases(table, max_phrase_len=max_phrase_len)

    from injoker_train.hp_rate import compute_hp_rates  # local import: hp_rate imports this module

    hp_rates = compute_hp_rates(
        {
            "self_cont": self_cont,
            "allies_cont": allies_cont,
            "allies_mask": allies_mask,
            "allies_hero_ids": allies_hero_ids,
            "enemies_cont": enemies_cont,
            "enemies_mask": enemies_mask,
            "enemies_hero_ids": enemies_hero_ids,
            "ally_creeps_cont": ally_creeps_cont,
            "ally_creeps_mask": ally_creeps_mask,
            "enemy_creeps_cont": enemy_creeps_cont,
            "enemy_creeps_mask": enemy_creeps_mask,
            "ally_structs_cont": ally_structs_cont,
            "ally_structs_mask": ally_structs_mask,
            "enemy_structs_cont": enemy_structs_cont,
            "enemy_structs_mask": enemy_structs_mask,
        },
        _scalar_col(table, "game_time_sec", np.float64),
        match_id,
        step_idx,
    )

    return EncodedTableBatch(
        match_id=match_id,
        step_idx=step_idx,
        rtg=rtg,
        self_cont=self_cont,
        inv_active_orbs=inv_active_orbs,
        inv_invoked_slots=inv_invoked_slots,
        inv_item_ids=inv_item_ids,
        inv_item_cont=inv_item_cont,
        inv_item_mask=inv_item_mask,
        aegis_target_idx=aegis_target_idx,
        allies_cont=allies_cont,
        allies_hero_ids=allies_hero_ids,
        allies_item_ids=allies_item_ids,
        allies_mask=allies_mask,
        enemies_cont=enemies_cont,
        enemies_hero_ids=enemies_hero_ids,
        enemies_item_ids=enemies_item_ids,
        enemies_mask=enemies_mask,
        forge_cont=forge_cont,
        forge_mask=forge_mask,
        ally_creeps_cont=ally_creeps_cont,
        ally_creeps_kinds=ally_creeps_kinds,
        ally_creeps_mask=ally_creeps_mask,
        enemy_creeps_cont=enemy_creeps_cont,
        enemy_creeps_kinds=enemy_creeps_kinds,
        enemy_creeps_mask=enemy_creeps_mask,
        ally_structs_cont=ally_structs_cont,
        ally_structs_kinds=ally_structs_kinds,
        ally_structs_targets=ally_structs_targets,
        ally_structs_mask=ally_structs_mask,
        enemy_structs_cont=enemy_structs_cont,
        enemy_structs_kinds=enemy_structs_kinds,
        enemy_structs_targets=enemy_structs_targets,
        enemy_structs_mask=enemy_structs_mask,
        proj_cont=proj_cont,
        proj_targets=proj_targets,
        proj_mask=proj_mask,
        rune_cont=rune_cont,
        rune_types=rune_types,
        rune_mask=rune_mask,
        ward_cont=ward_cont,
        ward_mask=ward_mask,
        action_in=action_in,
        action_target=action_target,
        **hp_rates,
    )
