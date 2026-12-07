import numpy as np

from injoker_train.features import WORLD_SCALE
from injoker_train.pre_order import shift_episode_to_pre_order
from injoker_train.tokens import ACTION_ATTACK_TARGET, ACTION_MOVE_POSITION, EOS_ID, PAD_ID, POLAR_ANGLE_START, POLAR_DIST_START

ENEMY_CREEP_START = 219
ENEMY_HERO_START = 198


def _episode(n: int = 3) -> dict[str, np.ndarray]:
    L = 8
    d = {
        "rtg": np.arange(n, dtype=np.float32),
        "self_cont": np.zeros((n, 62), dtype=np.float16),
        "enemy_creeps_cont": np.zeros((n, 16, 9), dtype=np.float16),
        "enemy_creeps_mask": np.zeros((n, 16), dtype=bool),
        "enemies_cont": np.zeros((n, 5, 30), dtype=np.float16),
        "enemies_hero_ids": np.zeros((n, 5), dtype=np.int16),
        "enemies_mask": np.zeros((n, 5), dtype=bool),
        "action_in": np.full((n, L), PAD_ID, dtype=np.int16),
        "action_target": np.full((n, L), PAD_ID, dtype=np.int16),
    }
    return d


def _set_creep(d, row, slot, x, y):
    d["enemy_creeps_mask"][row, slot] = True
    d["enemy_creeps_cont"][row, slot, 3] = x / WORLD_SCALE
    d["enemy_creeps_cont"][row, slot, 4] = y / WORLD_SCALE


def _set_phrase(d, row, toks):
    d["action_target"][row, : len(toks)] = toks
    d["action_target"][row, len(toks)] = EOS_ID
    d["action_in"][row, 0] = 0  # BOS placeholder
    d["action_in"][row, 1 : len(toks) + 1] = toks


def test_shift_pairs_previous_state_with_next_action_and_remaps_creep_slot():
    d = _episode(2)
    # Row 0 (pre): creep A at slot 0, creep B at slot 1.  Row 1 (post): order flipped by distance.
    _set_creep(d, 0, 0, 1000, 0)
    _set_creep(d, 0, 1, 2000, 0)
    _set_creep(d, 1, 0, 2010, 0)
    _set_creep(d, 1, 1, 1010, 0)
    d["self_cont"][:, 32] = [1.0, 0.0]  # attacking before the order, cleared after it
    _set_phrase(d, 1, [ACTION_ATTACK_TARGET, ENEMY_CREEP_START + 1])  # attacks creep A (slot 1 at row 1)
    out = shift_episode_to_pre_order(d)
    assert len(out["action_target"]) == 1
    assert out["self_cont"][0, 32] == 1.0  # state comes from row 0
    assert out["rtg"][0] == 0.0
    assert list(out["action_target"][0, :3]) == [ACTION_ATTACK_TARGET, ENEMY_CREEP_START + 0, EOS_ID]
    assert out["action_in"][0, 2] == ENEMY_CREEP_START + 0


def test_enemy_hero_remapped_by_hero_id():
    d = _episode(2)
    d["enemies_mask"][:, :2] = True
    d["enemies_hero_ids"][0, :2] = [7, 9]
    d["enemies_hero_ids"][1, :2] = [9, 7]
    _set_phrase(d, 1, [ACTION_ATTACK_TARGET, ENEMY_HERO_START + 0])  # hero 9
    out = shift_episode_to_pre_order(d)
    assert out["action_target"][0, 1] == ENEMY_HERO_START + 1


def test_polar_requantized_by_invoker_movement():
    d = _episode(2)
    # Invoker moved +300 in x between rows; target was 160 units straight "behind" (angle pi) at row 1.
    d["self_cont"][1, 6] = 300 / WORLD_SCALE
    a_bin = 16  # angle bin centred at ~pi
    _set_phrase(d, 1, [ACTION_MOVE_POSITION, POLAR_ANGLE_START + a_bin, POLAR_DIST_START + 2])
    out = shift_episode_to_pre_order(d)
    # From the row-0 position the target is ~+110 in x: angle bin 0 or 31, small distance.
    ang = int(out["action_target"][0, 1]) - POLAR_ANGLE_START
    assert ang in (0, 31)
    assert int(out["action_target"][0, 2]) - POLAR_DIST_START == 1
