"""Exact Python mirrors of Dota 2 hero/item/ability mappings and polar/minimap coordinate math."""

from __future__ import annotations

import math

from injoker_train.tokens import (
    ACTION_CAST_GLOBAL_POSITION,
    ACTION_CAST_NO_TARGET,
    ACTION_CAST_POSITION,
    ACTION_CAST_TARGET,
    ACTION_CAST_TOGGLE,
    INVOKE_ID,
    ITEM_START,
    ORB_START,
    SPELL_START,
)

# Exact Valve HeroID table from installed Dota 2 scripts/npc/heroes (fits HERO_VOCAB_SIZE = 160).
HERO_NAME_TO_ID: dict[str, int] = {
    "npc_dota_hero_antimage": 1,
    "npc_dota_hero_axe": 2,
    "npc_dota_hero_bane": 3,
    "npc_dota_hero_bloodseeker": 4,
    "npc_dota_hero_crystal_maiden": 5,
    "npc_dota_hero_drow_ranger": 6,
    "npc_dota_hero_earthshaker": 7,
    "npc_dota_hero_juggernaut": 8,
    "npc_dota_hero_mirana": 9,
    "npc_dota_hero_morphling": 10,
    "npc_dota_hero_nevermore": 11,
    "npc_dota_hero_phantom_lancer": 12,
    "npc_dota_hero_puck": 13,
    "npc_dota_hero_pudge": 14,
    "npc_dota_hero_razor": 15,
    "npc_dota_hero_sand_king": 16,
    "npc_dota_hero_storm_spirit": 17,
    "npc_dota_hero_sven": 18,
    "npc_dota_hero_tiny": 19,
    "npc_dota_hero_vengefulspirit": 20,
    "npc_dota_hero_windrunner": 21,
    "npc_dota_hero_zuus": 22,
    "npc_dota_hero_kunkka": 23,
    "npc_dota_hero_lina": 25,
    "npc_dota_hero_lion": 26,
    "npc_dota_hero_shadow_shaman": 27,
    "npc_dota_hero_slardar": 28,
    "npc_dota_hero_tidehunter": 29,
    "npc_dota_hero_witch_doctor": 30,
    "npc_dota_hero_lich": 31,
    "npc_dota_hero_riki": 32,
    "npc_dota_hero_enigma": 33,
    "npc_dota_hero_tinker": 34,
    "npc_dota_hero_sniper": 35,
    "npc_dota_hero_necrolyte": 36,
    "npc_dota_hero_warlock": 37,
    "npc_dota_hero_beastmaster": 38,
    "npc_dota_hero_queenofpain": 39,
    "npc_dota_hero_venomancer": 40,
    "npc_dota_hero_faceless_void": 41,
    "npc_dota_hero_skeleton_king": 42,
    "npc_dota_hero_death_prophet": 43,
    "npc_dota_hero_phantom_assassin": 44,
    "npc_dota_hero_pugna": 45,
    "npc_dota_hero_templar_assassin": 46,
    "npc_dota_hero_viper": 47,
    "npc_dota_hero_luna": 48,
    "npc_dota_hero_dragon_knight": 49,
    "npc_dota_hero_dazzle": 50,
    "npc_dota_hero_rattletrap": 51,
    "npc_dota_hero_leshrac": 52,
    "npc_dota_hero_furion": 53,
    "npc_dota_hero_life_stealer": 54,
    "npc_dota_hero_dark_seer": 55,
    "npc_dota_hero_clinkz": 56,
    "npc_dota_hero_omniknight": 57,
    "npc_dota_hero_enchantress": 58,
    "npc_dota_hero_huskar": 59,
    "npc_dota_hero_night_stalker": 60,
    "npc_dota_hero_broodmother": 61,
    "npc_dota_hero_bounty_hunter": 62,
    "npc_dota_hero_weaver": 63,
    "npc_dota_hero_jakiro": 64,
    "npc_dota_hero_batrider": 65,
    "npc_dota_hero_chen": 66,
    "npc_dota_hero_spectre": 67,
    "npc_dota_hero_ancient_apparition": 68,
    "npc_dota_hero_doom_bringer": 69,
    "npc_dota_hero_ursa": 70,
    "npc_dota_hero_spirit_breaker": 71,
    "npc_dota_hero_gyrocopter": 72,
    "npc_dota_hero_alchemist": 73,
    "npc_dota_hero_invoker": 74,
    "npc_dota_hero_silencer": 75,
    "npc_dota_hero_obsidian_destroyer": 76,
    "npc_dota_hero_lycan": 77,
    "npc_dota_hero_brewmaster": 78,
    "npc_dota_hero_shadow_demon": 79,
    "npc_dota_hero_lone_druid": 80,
    "npc_dota_hero_chaos_knight": 81,
    "npc_dota_hero_meepo": 82,
    "npc_dota_hero_treant": 83,
    "npc_dota_hero_ogre_magi": 84,
    "npc_dota_hero_undying": 85,
    "npc_dota_hero_rubick": 86,
    "npc_dota_hero_disruptor": 87,
    "npc_dota_hero_nyx_assassin": 88,
    "npc_dota_hero_naga_siren": 89,
    "npc_dota_hero_keeper_of_the_light": 90,
    "npc_dota_hero_wisp": 91,
    "npc_dota_hero_visage": 92,
    "npc_dota_hero_slark": 93,
    "npc_dota_hero_medusa": 94,
    "npc_dota_hero_troll_warlord": 95,
    "npc_dota_hero_centaur": 96,
    "npc_dota_hero_magnataur": 97,
    "npc_dota_hero_shredder": 98,
    "npc_dota_hero_bristleback": 99,
    "npc_dota_hero_tusk": 100,
    "npc_dota_hero_skywrath_mage": 101,
    "npc_dota_hero_abaddon": 102,
    "npc_dota_hero_elder_titan": 103,
    "npc_dota_hero_legion_commander": 104,
    "npc_dota_hero_techies": 105,
    "npc_dota_hero_ember_spirit": 106,
    "npc_dota_hero_earth_spirit": 107,
    "npc_dota_hero_abyssal_underlord": 108,
    "npc_dota_hero_terrorblade": 109,
    "npc_dota_hero_phoenix": 110,
    "npc_dota_hero_oracle": 111,
    "npc_dota_hero_winter_wyvern": 112,
    "npc_dota_hero_arc_warden": 113,
    "npc_dota_hero_monkey_king": 114,
    "npc_dota_hero_dark_willow": 119,
    "npc_dota_hero_pangolier": 120,
    "npc_dota_hero_grimstroke": 121,
    "npc_dota_hero_hoodwink": 123,
    "npc_dota_hero_void_spirit": 126,
    "npc_dota_hero_target_dummy": 127,
    "npc_dota_hero_snapfire": 128,
    "npc_dota_hero_mars": 129,
    "npc_dota_hero_ringmaster": 131,
    "npc_dota_hero_dawnbreaker": 135,
    "npc_dota_hero_marci": 136,
    "npc_dota_hero_primal_beast": 137,
    "npc_dota_hero_muerta": 138,
    "npc_dota_hero_kez": 145,
    "npc_dota_hero_largo": 155,
}

# Exact mirror of CanonicalItem::as_canonical_name (`0..=35`) in `crates/injoker-core/src/state.rs`.
CANONICAL_TO_ITEM_NAME: tuple[str, ...] = (
    "item_tango",
    "item_flask",
    "item_clarity",
    "item_enchanted_mango",
    "item_faerie_fire",
    "item_branches",
    "item_magic_wand",
    "item_bottle",
    "item_ward_observer",
    "item_ward_sentry",
    "item_dust",
    "item_smoke_of_deceit",
    "item_tpscroll",
    "item_phase_boots",
    "item_power_treads",
    "item_travel_boots",
    "item_hand_of_midas",
    "item_urn_of_shadows",
    "item_spirit_vessel",
    "item_witch_blade",
    "item_devastator",
    "item_rod_of_atos",
    "item_gungir",
    "item_force_staff",
    "item_hurricane_pike",
    "item_cyclone",
    "item_wind_waker",
    "item_blink",
    "item_orchid",
    "item_bloodthorn",
    "item_black_king_bar",
    "item_sphere",
    "item_sheepstick",
    "item_refresher",
    "item_shivas_guard",
    "item_other_active",
)

OTHER_ACTIVE_ITEM_ID: int = 35

# Exact mirror of CanonicalItem::from_item_name. Unknown non-empty `item_*` resolves to 35 (`OtherActive`).
ITEM_NAME_TO_CANONICAL: dict[str, int] = {
    "item_tango": 0,
    "item_tango_single": 0,
    "item_flask": 1,
    "item_clarity": 2,
    "item_enchanted_mango": 3,
    "item_faerie_fire": 4,
    "item_branches": 5,
    "item_magic_stick": 6,
    "item_magic_wand": 6,
    "item_bottle": 7,
    "item_ward_observer": 8,
    "item_ward_dispenser": 8,
    "item_ward_sentry": 9,
    "item_dust": 10,
    "item_smoke_of_deceit": 11,
    "item_tpscroll": 12,
    "item_phase_boots": 13,
    "item_power_treads": 14,
    "item_travel_boots": 15,
    "item_travel_boots_2": 15,
    "item_hand_of_midas": 16,
    "item_urn_of_shadows": 17,
    "item_spirit_vessel": 18,
    "item_witch_blade": 19,
    "item_devastator": 20,
    "item_rod_of_atos": 21,
    "item_gungir": 22,
    "item_force_staff": 23,
    "item_hurricane_pike": 24,
    "item_cyclone": 25,
    "item_wind_waker": 26,
    "item_blink": 27,
    "item_overwhelming_blink": 27,
    "item_swift_blink": 27,
    "item_arcane_blink": 27,
    "item_orchid": 28,
    "item_bloodthorn": 29,
    "item_black_king_bar": 30,
    "item_sphere": 31,
    "item_sheepstick": 32,
    "item_refresher": 33,
    "item_shivas_guard": 34,
}

# Concrete internal item names to inspect on Invoker when resolving a canonical item slot.
CANONICAL_ITEM_ALIASES: dict[int, tuple[str, ...]] = {
    0: ("item_tango", "item_tango_single"),
    6: ("item_magic_wand", "item_magic_stick"),
    8: ("item_ward_dispenser", "item_ward_observer"),
    15: ("item_travel_boots_2", "item_travel_boots"),
    27: (
        "item_arcane_blink",
        "item_swift_blink",
        "item_overwhelming_blink",
        "item_blink",
    ),
    35: (),
}
for _cid, _cname in enumerate(CANONICAL_TO_ITEM_NAME):
    CANONICAL_ITEM_ALIASES.setdefault(_cid, (_cname,))

# Approximate gold cost for canonical purchasable items (`BuyItem` legality check).
ITEM_APPROX_COST: dict[int, int] = {
    0: 90,
    1: 100,
    2: 50,
    3: 65,
    4: 65,
    5: 50,
    6: 450,
    7: 675,
    8: 0,
    9: 50,
    10: 80,
    11: 50,
    12: 100,
    13: 1500,
    14: 1400,
    15: 2500,
    16: 2200,
    17: 880,
    18: 2780,
    19: 2775,
    20: 5975,
    21: 2250,
    22: 5750,
    23: 2200,
    24: 4450,
    25: 2625,
    26: 6825,
    27: 2250,
    28: 3275,
    29: 6625,
    30: 4050,
    31: 4600,
    32: 5200,
    33: 5000,
    34: 5175,
}

ORB_ABILITY_NAMES: tuple[str, ...] = (
    "invoker_quas",
    "invoker_wex",
    "invoker_exort",
)

SPELL_ABILITY_NAMES: tuple[str, ...] = (
    "invoker_cold_snap",
    "invoker_ghost_walk",
    "invoker_ice_wall",
    "invoker_emp",
    "invoker_tornado",
    "invoker_alacrity",
    "invoker_sun_strike",
    "invoker_forge_spirit",
    "invoker_chaos_meteor",
    "invoker_deafening_blast",
)
SPELL_NAME_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(SPELL_ABILITY_NAMES)}

TALENT_NAMES: tuple[str, ...] = (
    "special_bonus_unique_invoker_ice_wall_dps",
    "special_bonus_unique_invoker_3",
    "special_bonus_unique_invoker_5",
    "special_bonus_unique_invoker_9",
    "special_bonus_unique_invoker_13",
    "special_bonus_unique_invoker_forged_spirit_armor_reduction",
    "special_bonus_unique_invoker_2",
    "special_bonus_unique_invoker_additional_chaos_meteors",
)

# Cast-mode compatibility sets indexed by canonical InvokerSpell ID (0..=9)
NO_TARGET_SPELLS: frozenset[int] = frozenset({1, 2, 7})  # GhostWalk, IceWall, ForgeSpirit
POS_SPELLS: frozenset[int] = frozenset({2, 3, 4, 6, 8, 9})  # IceWall, EMP, Tornado, SunStrike, Meteor, Blast
GLOBAL_POS_SPELLS: frozenset[int] = frozenset({6})  # SunStrike
UNIT_TARGET_SPELLS: frozenset[int] = frozenset({0, 5, 6})  # ColdSnap, Alacrity, SunStrike(alt/hero)

# Cast-mode compatibility sets indexed by CanonicalItem ID (0..=35)
NO_TARGET_ITEMS: frozenset[int] = frozenset({3, 4, 6, 7, 10, 11, 13, 14, 30, 33, 34, 35})
POS_ITEMS: frozenset[int] = frozenset({0, 5, 8, 9, 12, 15, 22, 27, 35})
GLOBAL_POS_ITEMS: frozenset[int] = frozenset({12, 15})
UNIT_TARGET_ITEMS: frozenset[int] = frozenset({1, 2, 3, 7, 15, 16, 17, 18, 21, 23, 24, 25, 26, 28, 29, 31, 32, 35})
TOGGLE_ITEMS: frozenset[int] = frozenset({8, 14, 35})

# Subject token IDs -> allowed target groups for CastTarget
ALLY_TARGET_SUBJECTS: frozenset[int] = frozenset(
    {
        SPELL_START + 5,  # Alacrity
        *(ITEM_START + idx for idx in (1, 2, 3, 7, 15, 17, 18, 23, 24, 26, 31, 35)),
    }
)
ENEMY_TARGET_SUBJECTS: frozenset[int] = frozenset(
    {
        SPELL_START + 0,  # ColdSnap
        SPELL_START + 6,  # SunStrike
        *(ITEM_START + idx for idx in (16, 17, 18, 21, 23, 24, 25, 26, 28, 29, 32, 35)),
    }
)

# Cast action compatibility summary by cast token ID for O(1) subject masking
CAST_ALLOWED_ORBS_AND_INVOKE: frozenset[int] = frozenset({ACTION_CAST_NO_TARGET})

# Exact polar & minimap constants from `crates/injoker-core/src/constants.rs`
POLAR_ANGLE_BINS: int = 32
POLAR_DIST_BINS: int = 16
POLAR_DIST_EDGES: tuple[float, ...] = (
    0.0,
    75.0,
    150.0,
    225.0,
    325.0,
    450.0,
    600.0,
    775.0,
    975.0,
    1200.0,
    1475.0,
    1800.0,
    2200.0,
    2700.0,
    3400.0,
    4500.0,
)
WORLD_MIN_COORD: float = -9000.0
WORLD_MAX_COORD: float = 9000.0
MINIMAP_GRID_SIZE: int = 32

# Mid corridor check matching `crates/injoker-core/src/constants.rs`
MID_MIN_COORD: float = -4800.0
MID_MAX_COORD: float = 4800.0
MID_CORRIDOR_HALF_WIDTH: float = 1600.0


def canonicalize_item_name(name: str) -> int:
    """Maps a Dota 2 internal `item_*` string onto `CanonicalItem` (`0..=35`)."""
    return ITEM_NAME_TO_CANONICAL.get(name, OTHER_ACTIVE_ITEM_ID)


def hero_name_to_id(name: str) -> int:
    """Maps `npc_dota_hero_*` onto Valve's numeric HeroID (0 if unknown)."""
    return HERO_NAME_TO_ID.get(name, 0)


def talent_slot_from_name(name: str) -> int:
    """Exact mirror of `talent_slot_from_name` in `crates/injoker-normalizer/src/action.rs`."""
    try:
        return TALENT_NAMES.index(name)
    except ValueError:
        h = 2_166_136_261
        for b in name.encode("utf-8"):
            h = ((h ^ b) * 16_777_619) & 0xFFFF_FFFF
        return h % 8


def polar_to_delta(angle_bin: int, dist_bin: int) -> tuple[float, float]:
    """Exact mirror of `PolarCoord::to_approx_delta` in `crates/injoker-core/src/action.rs`."""
    a_idx = max(0, min(int(angle_bin), POLAR_ANGLE_BINS - 1))
    d_idx = max(0, min(int(dist_bin), POLAR_DIST_BINS - 1))

    angle = (float(a_idx) + 0.5) * (math.tau / float(POLAR_ANGLE_BINS))
    if d_idx + 1 < len(POLAR_DIST_EDGES):
        radius = 0.5 * (POLAR_DIST_EDGES[d_idx] + POLAR_DIST_EDGES[d_idx + 1])
    else:
        radius = POLAR_DIST_EDGES[d_idx] + 500.0
    return (radius * math.cos(angle), radius * math.sin(angle))


def minimap_to_world(x_bin: int, y_bin: int) -> tuple[float, float]:
    """Exact mirror of `MinimapCoord::to_approx_world_pos` in `crates/injoker-core/src/action.rs`."""
    xb = max(0, min(int(x_bin), MINIMAP_GRID_SIZE - 1))
    yb = max(0, min(int(y_bin), MINIMAP_GRID_SIZE - 1))
    cell = (WORLD_MAX_COORD - WORLD_MIN_COORD) / float(MINIMAP_GRID_SIZE)
    x = WORLD_MIN_COORD + (float(xb) + 0.5) * cell
    y = WORLD_MIN_COORD + (float(yb) + 0.5) * cell
    return (x, y)


def is_in_mid_corridor(x: float, y: float) -> bool:
    """Exact mirror of `is_in_mid_lane` in `crates/injoker-core/src/constants.rs`."""
    return (
        MID_MIN_COORD <= x <= MID_MAX_COORD
        and MID_MIN_COORD <= y <= MID_MAX_COORD
        and abs(x - y) <= MID_CORRIDOR_HALF_WIDTH
    )


def cast_subject_allowed(cast_kind_id: int, subject_id: int) -> bool:
    """Returns True when `subject_id` (Orb/Invoke/Spell/Item) is compatible with `cast_kind_id`."""
    if ORB_START <= subject_id < ORB_START + 3 or subject_id == INVOKE_ID:
        return cast_kind_id == ACTION_CAST_NO_TARGET
    if SPELL_START <= subject_id < SPELL_START + 10:
        s_idx = subject_id - SPELL_START
        if cast_kind_id == ACTION_CAST_NO_TARGET:
            return s_idx in NO_TARGET_SPELLS
        if cast_kind_id == ACTION_CAST_POSITION:
            return s_idx in POS_SPELLS
        if cast_kind_id == ACTION_CAST_GLOBAL_POSITION:
            return s_idx in GLOBAL_POS_SPELLS
        if cast_kind_id == ACTION_CAST_TARGET:
            return s_idx in UNIT_TARGET_SPELLS
        return False
    if ITEM_START <= subject_id <= ITEM_START + OTHER_ACTIVE_ITEM_ID:
        i_idx = subject_id - ITEM_START
        if cast_kind_id == ACTION_CAST_NO_TARGET:
            return i_idx in NO_TARGET_ITEMS
        if cast_kind_id == ACTION_CAST_POSITION:
            return i_idx in POS_ITEMS
        if cast_kind_id == ACTION_CAST_GLOBAL_POSITION:
            return i_idx in GLOBAL_POS_ITEMS
        if cast_kind_id == ACTION_CAST_TARGET:
            return i_idx in UNIT_TARGET_ITEMS
        if cast_kind_id == ACTION_CAST_TOGGLE:
            return i_idx in TOGGLE_ITEMS
        return False
    return False
