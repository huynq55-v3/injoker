"""Exact Python mirror of `crates/injoker-core/src/token.rs` (VOCAB_SIZE = 247)."""

from __future__ import annotations

from enum import Enum, auto
import numpy as np

VOCAB_SIZE: int = 247

PAD_ID: int = 0
BOS_ID: int = 1
EOS_ID: int = 2

DELAY_START: int = 3
DELAY_END: int = 7  # Wait1=3, Wait2=4, Wait4=5, Wait8=6, Wait16=7

ACTION_TYPE_START: int = 8
ACTION_TYPE_END: int = 22

# Exact ActionTypeToken IDs (ACTION_TYPE_START + enum index)
ACTION_MOVE_POSITION: int = 8
ACTION_MOVE_DIRECTION: int = 9
ACTION_MOVE_GLOBAL: int = 10
ACTION_ATTACK_MOVE: int = 11
ACTION_ATTACK_TARGET: int = 12
ACTION_CAST_NO_TARGET: int = 13
ACTION_CAST_POSITION: int = 14
ACTION_CAST_GLOBAL_POSITION: int = 15
ACTION_CAST_TARGET: int = 16
ACTION_CAST_TOGGLE: int = 17
ACTION_BUY_ITEM: int = 18
ACTION_STOP: int = 19
ACTION_HOLD_POSITION: int = 20
ACTION_UPGRADE_ABILITY: int = 21
ACTION_PICKUP_RUNE: int = 22

ORB_START: int = 23
ORB_END: int = 25  # Quas=23, Wex=24, Exort=25
INVOKE_ID: int = 26
SPELL_START: int = 27
SPELL_END: int = 36
ITEM_START: int = 37
ITEM_END: int = 72
TALENT_START: int = 73
TALENT_END: int = 80

POLAR_ANGLE_START: int = 81
POLAR_ANGLE_END: int = 112
POLAR_DIST_START: int = 113
POLAR_DIST_END: int = 128

MINIMAP_X_START: int = 129
MINIMAP_X_END: int = 160
MINIMAP_Y_START: int = 161
MINIMAP_Y_END: int = 192

TARGET_START: int = 193
TARGET_END: int = 246
SELF_HERO_ID: int = 193
ALLY_HERO_START: int = 194
ENEMY_HERO_START: int = 198
ALLY_CREEP_START: int = 203
ENEMY_CREEP_START: int = 219
ALLY_STRUCTURE_START: int = 235
ENEMY_STRUCTURE_START: int = 239
RUNE_START: int = 243
FORGE_SPIRIT_START: int = 245

NUM_TARGET_SLOTS: int = TARGET_END - TARGET_START + 1  # 54
TARGET_REF_NUM_EMBEDDINGS: int = NUM_TARGET_SLOTS + 1  # 55 (0 = none/-1, 1..54 = slot)

DELAY_TOKEN_IDS: tuple[int, ...] = tuple(range(DELAY_START, DELAY_END + 1))
MOVE_TOKEN_IDS: tuple[int, ...] = (
    ACTION_MOVE_POSITION,
    ACTION_MOVE_DIRECTION,
    ACTION_MOVE_GLOBAL,
)
CAST_ACTION_TYPE_IDS: tuple[int, ...] = (
    ACTION_CAST_NO_TARGET,
    ACTION_CAST_POSITION,
    ACTION_CAST_GLOBAL_POSITION,
    ACTION_CAST_TARGET,
    ACTION_CAST_TOGGLE,
)
COMBAT_SPELL_TOKEN_IDS: tuple[int, ...] = (
    *CAST_ACTION_TYPE_IDS,
    *range(ORB_START, ORB_END + 1),
    INVOKE_ID,
    *range(SPELL_START, SPELL_END + 1),
    *range(ITEM_START, ITEM_END + 1),
)
MINIMAP_TOKEN_IDS: tuple[int, ...] = tuple(range(MINIMAP_X_START, MINIMAP_Y_END + 1))
TARGET_TOKEN_IDS: tuple[int, ...] = tuple(range(TARGET_START, TARGET_END + 1))

DELAY_NAMES: tuple[str, ...] = ("Wait1", "Wait2", "Wait4", "Wait8", "Wait16")
ACTION_TYPE_NAMES: tuple[str, ...] = (
    "MovePosition",
    "MoveDirection",
    "MoveGlobal",
    "AttackMove",
    "AttackTarget",
    "CastNoTarget",
    "CastPosition",
    "CastGlobalPosition",
    "CastTarget",
    "CastToggle",
    "BuyItem",
    "Stop",
    "HoldPosition",
    "UpgradeAbility",
    "PickupRune",
)
ORB_NAMES: tuple[str, ...] = ("Q", "W", "E")
SPELL_NAMES: tuple[str, ...] = (
    "ColdSnap",
    "GhostWalk",
    "IceWall",
    "Emp",
    "Tornado",
    "Alacrity",
    "SunStrike",
    "ForgeSpirit",
    "ChaosMeteor",
    "DeafeningBlast",
)
ITEM_NAMES: tuple[str, ...] = (
    "Tango",
    "HealingSalve",
    "Clarity",
    "EnchantedMango",
    "FaerieFire",
    "IronBranch",
    "MagicWand",
    "Bottle",
    "ObserverWard",
    "SentryWard",
    "DustOfAppearance",
    "SmokeOfDeceit",
    "TownPortalScroll",
    "PhaseBoots",
    "PowerTreads",
    "BootsOfTravel",
    "HandOfMidas",
    "UrnOfShadows",
    "SpiritVessel",
    "WitchBlade",
    "Parasma",
    "RodOfAtos",
    "Gleipnir",
    "ForceStaff",
    "HurricanePike",
    "EulsScepter",
    "WindWaker",
    "BlinkDagger",
    "OrchidMalevolence",
    "Bloodthorn",
    "BlackKingBar",
    "LinkensSphere",
    "ScytheOfVyse",
    "RefresherOrb",
    "ShivasGuard",
    "OtherActive",
)


def _build_token_names() -> tuple[str, ...]:
    names: list[str] = ["<PAD>", "<BOS>", "<EOS>"]
    names.extend(DELAY_NAMES)
    names.extend(ACTION_TYPE_NAMES)
    names.extend(f"Orb:{o}" for o in ORB_NAMES)
    names.append("Invoke")
    names.extend(f"Spell:{s}" for s in SPELL_NAMES)
    names.extend(f"Item:{it}" for it in ITEM_NAMES)
    names.extend(f"Talent:{i}" for i in range(8))
    names.extend(f"PolarAngle:{i}" for i in range(32))
    names.extend(f"PolarDist:{i}" for i in range(16))
    names.extend(f"MinimapX:{i}" for i in range(32))
    names.extend(f"MinimapY:{i}" for i in range(32))
    names.append("Target:Self")
    names.extend(f"Target:AllyHero({i})" for i in range(4))
    names.extend(f"Target:EnemyHero({i})" for i in range(5))
    names.extend(f"Target:AllyCreep({i})" for i in range(16))
    names.extend(f"Target:EnemyCreep({i})" for i in range(16))
    names.extend(f"Target:AllyStruct({i})" for i in range(4))
    names.extend(f"Target:EnemyStruct({i})" for i in range(4))
    names.extend(f"Target:Rune({i})" for i in range(2))
    names.extend(f"Target:ForgeSpirit({i})" for i in range(2))
    assert len(names) == VOCAB_SIZE
    return tuple(names)


TOKEN_NAMES: tuple[str, ...] = _build_token_names()


def token_id_to_name(token_id: int) -> str:
    """Decodes an integer token ID (`0..246`) into a concise Dota 2 symbol."""
    if 0 <= token_id < VOCAB_SIZE:
        return TOKEN_NAMES[token_id]
    return f"Unknown({token_id})"


def decode_phrase(token_ids: list[int] | np.ndarray) -> list[str]:
    """Decodes a sequence of action token IDs, stripping trailing `<PAD>`/`<EOS>`."""
    out: list[str] = []
    for raw in token_ids:
        tid = int(raw)
        if tid in (PAD_ID, BOS_ID, EOS_ID):
            continue
        out.append(token_id_to_name(tid))
    return out


def target_token_to_embed_idx(values: np.ndarray) -> np.ndarray:
    """Maps raw target token IDs (`193..=246`) to `1..=54`, and `-1`/invalid to `0`."""
    arr = np.asarray(values, dtype=np.int64)
    valid = (arr >= TARGET_START) & (arr <= TARGET_END)
    out = np.zeros_like(arr, dtype=np.int64)
    out[valid] = arr[valid] - TARGET_START + 1
    return out


class GrammarState(Enum):
    """Exact mirror of `injoker_core::token::GrammarState`."""

    EXPECT_ACTION_OR_WAIT = auto()
    EXPECT_SUBJECT_DONE = auto()
    EXPECT_SUBJECT_POLAR = auto()
    EXPECT_SUBJECT_MINIMAP = auto()
    EXPECT_SUBJECT_TARGET = auto()
    EXPECT_POLAR_ANGLE = auto()
    EXPECT_POLAR_DIST = auto()
    EXPECT_MINIMAP_X = auto()
    EXPECT_MINIMAP_Y = auto()
    EXPECT_TARGET = auto()


class GrammarFSM:
    """Validates autoregressive token sequences and provides valid-token logit masks."""

    @staticmethod
    def advance(state: GrammarState, token_id: int) -> GrammarState:
        if state == GrammarState.EXPECT_ACTION_OR_WAIT:
            if token_id in (BOS_ID, EOS_ID) or (DELAY_START <= token_id <= DELAY_END):
                return GrammarState.EXPECT_ACTION_OR_WAIT
            if token_id in (ACTION_STOP, ACTION_HOLD_POSITION):
                return GrammarState.EXPECT_ACTION_OR_WAIT
            if token_id in (ACTION_MOVE_POSITION, ACTION_MOVE_DIRECTION, ACTION_ATTACK_MOVE):
                return GrammarState.EXPECT_POLAR_ANGLE
            if token_id == ACTION_MOVE_GLOBAL:
                return GrammarState.EXPECT_MINIMAP_X
            if token_id in (ACTION_ATTACK_TARGET, ACTION_PICKUP_RUNE):
                return GrammarState.EXPECT_TARGET
            if token_id in (
                ACTION_CAST_NO_TARGET,
                ACTION_CAST_TOGGLE,
                ACTION_BUY_ITEM,
                ACTION_UPGRADE_ABILITY,
            ):
                return GrammarState.EXPECT_SUBJECT_DONE
            if token_id == ACTION_CAST_POSITION:
                return GrammarState.EXPECT_SUBJECT_POLAR
            if token_id == ACTION_CAST_GLOBAL_POSITION:
                return GrammarState.EXPECT_SUBJECT_MINIMAP
            if token_id == ACTION_CAST_TARGET:
                return GrammarState.EXPECT_SUBJECT_TARGET
            raise ValueError(f"Unexpected token_id={token_id} in state={state.name}")

        if state in (
            GrammarState.EXPECT_SUBJECT_DONE,
            GrammarState.EXPECT_SUBJECT_POLAR,
            GrammarState.EXPECT_SUBJECT_MINIMAP,
            GrammarState.EXPECT_SUBJECT_TARGET,
        ):
            if not (ORB_START <= token_id <= TALENT_END):
                raise ValueError(f"Expected subject token, got token_id={token_id} in {state.name}")
            if state == GrammarState.EXPECT_SUBJECT_DONE:
                return GrammarState.EXPECT_ACTION_OR_WAIT
            if state == GrammarState.EXPECT_SUBJECT_POLAR:
                return GrammarState.EXPECT_POLAR_ANGLE
            if state == GrammarState.EXPECT_SUBJECT_MINIMAP:
                return GrammarState.EXPECT_MINIMAP_X
            return GrammarState.EXPECT_TARGET

        if state == GrammarState.EXPECT_POLAR_ANGLE:
            if POLAR_ANGLE_START <= token_id <= POLAR_ANGLE_END:
                return GrammarState.EXPECT_POLAR_DIST
            raise ValueError(f"Expected PolarAngle token, got {token_id}")

        if state == GrammarState.EXPECT_POLAR_DIST:
            if POLAR_DIST_START <= token_id <= POLAR_DIST_END:
                return GrammarState.EXPECT_ACTION_OR_WAIT
            raise ValueError(f"Expected PolarDist token, got {token_id}")

        if state == GrammarState.EXPECT_MINIMAP_X:
            if MINIMAP_X_START <= token_id <= MINIMAP_X_END:
                return GrammarState.EXPECT_MINIMAP_Y
            raise ValueError(f"Expected MinimapX token, got {token_id}")

        if state == GrammarState.EXPECT_MINIMAP_Y:
            if MINIMAP_Y_START <= token_id <= MINIMAP_Y_END:
                return GrammarState.EXPECT_ACTION_OR_WAIT
            raise ValueError(f"Expected MinimapY token, got {token_id}")

        if state == GrammarState.EXPECT_TARGET:
            if TARGET_START <= token_id <= TARGET_END:
                return GrammarState.EXPECT_ACTION_OR_WAIT
            raise ValueError(f"Expected Target token, got {token_id}")

        raise ValueError(f"Unhandled GrammarState={state}")

    @staticmethod
    def validate_sequence(token_ids: list[int] | np.ndarray) -> bool:
        state = GrammarState.EXPECT_ACTION_OR_WAIT
        try:
            for raw in token_ids:
                tok = int(raw)
                if tok == PAD_ID:
                    continue
                state = GrammarFSM.advance(state, tok)
            return state == GrammarState.EXPECT_ACTION_OR_WAIT
        except ValueError:
            return False

    @staticmethod
    def valid_token_mask(state: GrammarState) -> np.ndarray:
        mask = np.zeros(VOCAB_SIZE, dtype=bool)
        if state == GrammarState.EXPECT_ACTION_OR_WAIT:
            mask[EOS_ID] = True
            mask[DELAY_START : DELAY_END + 1] = True
            mask[ACTION_TYPE_START : ACTION_TYPE_END + 1] = True
        elif state in (
            GrammarState.EXPECT_SUBJECT_DONE,
            GrammarState.EXPECT_SUBJECT_POLAR,
            GrammarState.EXPECT_SUBJECT_MINIMAP,
            GrammarState.EXPECT_SUBJECT_TARGET,
        ):
            mask[ORB_START : TALENT_END + 1] = True
        elif state == GrammarState.EXPECT_POLAR_ANGLE:
            mask[POLAR_ANGLE_START : POLAR_ANGLE_END + 1] = True
        elif state == GrammarState.EXPECT_POLAR_DIST:
            mask[POLAR_DIST_START : POLAR_DIST_END + 1] = True
        elif state == GrammarState.EXPECT_MINIMAP_X:
            mask[MINIMAP_X_START : MINIMAP_X_END + 1] = True
        elif state == GrammarState.EXPECT_MINIMAP_Y:
            mask[MINIMAP_Y_START : MINIMAP_Y_END + 1] = True
        elif state == GrammarState.EXPECT_TARGET:
            mask[TARGET_START : TARGET_END + 1] = True
        return mask
