"""Parity, legality, rolling-cache, latency, and HTTP tests for `injoker-serve`."""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import time
import unittest
import urllib.request

import numpy as np
import pyarrow.parquet as pq
import torch

from injoker_train.dota_mappings import HERO_NAME_TO_ID, minimap_to_world, polar_to_delta
from injoker_train.features import REQUIRED_PARQUET_COLUMNS, encode_table_features
from injoker_train.live_policy import InvokerPolicyRunner, LiveStateEncoder
from injoker_train.model import InvokerDecisionTransformer, ModelConfig
from injoker_train.serve import create_server
from injoker_train.tokens import (
    ACTION_ATTACK_TARGET,
    ACTION_BUY_ITEM,
    ACTION_CAST_NO_TARGET,
    ACTION_CAST_TARGET,
    ACTION_UPGRADE_ABILITY,
    ALLY_CREEP_START,
    ALLY_HERO_START,
    ALLY_STRUCTURE_START,
    BOS_ID,
    ENEMY_CREEP_START,
    ENEMY_HERO_START,
    ENEMY_STRUCTURE_START,
    EOS_ID,
    FORGE_SPIRIT_START,
    INVOKE_ID,
    ITEM_START,
    ORB_START,
    PAD_ID,
    RUNE_START,
    SELF_HERO_ID,
    SPELL_START,
    GrammarFSM,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_PARQUET = REPO_ROOT / "data" / "match_9123586091.parquet"
CHECKPOINT_PATH = REPO_ROOT / "checkpoint5000.pt"


def _row_to_live_obs(table, row_idx: int) -> dict:
    """Reconstructs a live JSON observation dict from a `schema_version=2` Parquet row."""
    id_to_hero = {v: k for k, v in HERO_NAME_TO_ID.items()}

    def col(name: str):
        return table.column(name)[row_idx].as_py()

    # Deterministic synthetic UIDs preserving slot identity for target_uid back-references
    tok_to_uid: dict[int, int] = {SELF_HERO_ID: 1}
    allies = []
    allies_raw = col("allies_features")
    allies_items = col("allies_item_ids")
    for s_idx in range(4):
        row = allies_raw[s_idx * 13 : (s_idx + 1) * 13]
        if row[0] <= 0.5:
            continue
        uid = 10 + s_idx
        tok_to_uid[ALLY_HERO_START + s_idx] = uid
        items = []
        for islot in range(6):
            cid = allies_items[s_idx * 6 + islot]
            if cid >= 0:
                items.append({"slot": islot, "canonical_id": int(cid)})
        allies.append(
            {
                "uid": uid,
                "hero_id": int(round(row[1])),
                "hero_name": id_to_hero.get(int(round(row[1])), ""),
                "x": float(row[2]),
                "y": float(row[3]),
                "z": float(row[4]),
                "facing_rad": float(row[5]),
                "hp": float(row[6]) * 1000.0,
                "max_hp": 1000.0,
                "mana": float(row[7]) * 1000.0,
                "max_mana": 1000.0,
                "level": int(round(row[8])),
                "is_alive": row[9] > 0.5,
                "ult_cooldown": float(row[10]),
                "tp_cooldown": float(row[11]),
                "status_flags": int(round(row[12])),
                "items": items,
            }
        )

    enemies = []
    enemies_raw = col("enemies_features")
    enemies_items = col("enemies_item_ids")
    for s_idx in range(5):
        row = enemies_raw[s_idx * 18 : (s_idx + 1) * 18]
        if row[0] <= 0.5:
            continue
        uid = 20 + s_idx
        tok_to_uid[ENEMY_HERO_START + s_idx] = uid
        items = []
        for islot in range(6):
            cid = enemies_items[s_idx * 6 + islot]
            if cid >= 0:
                items.append({"slot": islot, "canonical_id": int(cid)})
        max_hp = max(float(row[14]), 1.0)
        enemies.append(
            {
                "uid": uid,
                "hero_id": int(round(row[1])),
                "hero_name": id_to_hero.get(int(round(row[1])), f"enemy_{s_idx}"),
                "visible": row[2] > 0.5,
                "fog_s": float(row[3]),
                "x": float(row[4]),
                "y": float(row[5]),
                "z": float(row[6]),
                "facing_rad": float(row[7]),
                "hp": float(row[8]) * max_hp,
                "max_hp": max_hp,
                "mana": float(row[9]) * 1000.0,
                "max_mana": 1000.0,
                "attack_damage": float(row[10]),
                "move_speed": float(row[11]),
                "level": int(round(row[12])),
                "is_alive": row[13] > 0.5,
                "armor": float(row[15]),
                "is_attacking": row[16] > 0.5,
                "status_flags": int(round(row[17])),
                "items": items,
            }
        )

    forge_spirits = []
    forge_raw = col("forge_spirits_features")
    for s_idx in range(2):
        row = forge_raw[s_idx * 7 : (s_idx + 1) * 7]
        if row[0] <= 0.5:
            continue
        uid = 30 + s_idx
        tok_to_uid[FORGE_SPIRIT_START + s_idx] = uid
        forge_spirits.append(
            {
                "uid": uid,
                "x": float(row[1]),
                "y": float(row[2]),
                "z": float(row[3]),
                "hp": float(row[4]),
                "max_hp": float(row[5]),
                "is_attacking": row[6] > 0.5,
            }
        )

    def decode_creep_list(flat, tok_base, uid_base):
        out = []
        for s_idx in range(16):
            row = flat[s_idx * 8 : (s_idx + 1) * 8]
            if row[0] <= 0.5:
                continue
            uid = uid_base + s_idx
            tok_to_uid[tok_base + s_idx] = uid
            out.append(
                {
                    "uid": uid,
                    "kind": int(round(row[1])),
                    "x": float(row[2]),
                    "y": float(row[3]),
                    "z": float(row[4]),
                    "hp": float(row[5]),
                    "max_hp": float(row[6]),
                    "is_attacking": row[7] > 0.5,
                }
            )
        return out

    ally_creeps = decode_creep_list(col("ally_creeps_features"), ALLY_CREEP_START, 100)
    enemy_creeps = decode_creep_list(col("enemy_creeps_features"), ENEMY_CREEP_START, 200)

    def assign_struct_uids(flat, tok_base, uid_base):
        for s_idx in range(4):
            row = flat[s_idx * 9 : (s_idx + 1) * 9]
            if row[0] > 0.5:
                tok_to_uid[tok_base + s_idx] = uid_base + s_idx

    ally_st_raw = col("ally_structures_features")
    enemy_st_raw = col("enemy_structures_features")
    assign_struct_uids(ally_st_raw, ALLY_STRUCTURE_START, 300)
    assign_struct_uids(enemy_st_raw, ENEMY_STRUCTURE_START, 310)

    def decode_struct_list(flat, uid_base):
        out = []
        for s_idx in range(4):
            row = flat[s_idx * 9 : (s_idx + 1) * 9]
            if row[0] <= 0.5:
                continue
            tgt_tok = int(round(row[8]))
            out.append(
                {
                    "uid": uid_base + s_idx,
                    "kind": int(round(row[1])),
                    "tier": float(row[2]),
                    "x": float(row[3]),
                    "y": float(row[4]),
                    "z": float(row[5]),
                    "hp_ratio": float(row[6]),
                    "is_alive": row[7] > 0.5,
                    "target_uid": tok_to_uid.get(tgt_tok, -1),
                }
            )
        return out

    ally_structures = decode_struct_list(ally_st_raw, 300)
    enemy_structures = decode_struct_list(enemy_st_raw, 310)

    runes = []
    runes_raw = col("runes_features")
    for s_idx in range(2):
        row = runes_raw[s_idx * 5 : (s_idx + 1) * 5]
        if row[0] <= 0.5:
            continue
        uid = 400 + s_idx
        tok_to_uid[RUNE_START + s_idx] = uid
        runes.append(
            {
                "uid": uid,
                "rune_id": s_idx,
                "rune_type": int(round(row[1])),
                "x": float(row[2]),
                "y": float(row[3]),
                "z": float(row[4]),
            }
        )

    projs = []
    proj_raw = col("projectiles_features")
    for s_idx in range(12):
        row = proj_raw[s_idx * 7 : (s_idx + 1) * 7]
        if row[0] <= 0.5:
            continue
        tgt_tok = int(round(row[6]))
        projs.append(
            {
                "is_ally": row[1] > 0.5,
                "x": float(row[2]),
                "y": float(row[3]),
                "z": float(row[4]),
                "move_speed": float(row[5]),
                "target_uid": tok_to_uid.get(tgt_tok, -1),
            }
        )

    wards = []
    wards_raw = col("ally_wards_features")
    for s_idx in range(6):
        row = wards_raw[s_idx * 5 : (s_idx + 1) * 5]
        if row[0] <= 0.5:
            continue
        wards.append(
            {"is_sentry": row[1] > 0.5, "x": float(row[2]), "y": float(row[3]), "z": float(row[4])}
        )

    inv_items = []
    inv_items_raw = col("inv_items_features")
    slot_map = {9: 15, 10: 16}
    for s_pos in range(11):
        row = inv_items_raw[s_pos * 5 : (s_pos + 1) * 5]
        if row[0] <= 0.5:
            continue
        inv_items.append(
            {
                "slot": slot_map.get(s_pos, s_pos),
                "canonical_id": int(round(row[1])),
                "cooldown": float(row[2]),
                "charges": int(round(row[3])),
                "is_ready": row[4] > 0.5,
                "mana_cost": 0.0,
            }
        )

    c_raw = col("courier_features")
    courier = {
        "present": c_raw[0] > 0.5,
        "x": float(c_raw[1]),
        "y": float(c_raw[2]),
        "z": float(c_raw[3]),
        "is_alive": c_raw[4] > 0.5,
        "delivery_state": float(c_raw[5]),
    }

    inv_pos = col("inv_pos")
    return {
        "rtg": float(col("return_to_go")),
        "game_time_sec": float(col("game_time_sec")),
        "is_daytime": bool(col("is_daytime")),
        "team_id": int(col("team_id")),
        "ally_glyph_cooldown": float(col("ally_glyph_cooldown")),
        "roshan_time_since_died": float(col("roshan_time_since_died")),
        "aegis_holder_uid": tok_to_uid.get(int(col("aegis_holder_target_id")), -1),
        "invoker": {
            "uid": 1,
            "x": float(inv_pos[0]),
            "y": float(inv_pos[1]),
            "z": float(inv_pos[2]),
            "facing_rad": float(col("inv_facing_rad")),
            "hp": int(col("inv_hp")),
            "max_hp": int(col("inv_max_hp")),
            "mana": float(col("inv_mana")),
            "max_mana": float(col("inv_max_mana")),
            "attack_speed": float(col("inv_attack_speed")),
            "attack_damage": int(col("inv_attack_damage")),
            "armor": float(col("inv_armor")),
            "move_speed": int(col("inv_move_speed")),
            "level": int(col("inv_level")),
            "xp": int(col("inv_xp")),
            "gold": int(col("inv_gold")),
            "net_worth": int(col("inv_net_worth")),
            "last_hits": int(col("inv_last_hits")),
            "denies": int(col("inv_denies")),
            "kills": int(col("inv_kills")),
            "deaths": int(col("inv_deaths")),
            "assists": int(col("inv_assists")),
            "is_alive": bool(col("inv_is_alive")),
            "respawn_time_sec": float(col("inv_respawn_time_sec")),
            "is_attacking": bool(col("inv_is_attacking")),
            "status_flags": int(col("inv_status_flags")),
            "orb_levels": list(col("inv_orb_levels")),
            "active_orbs": list(col("inv_active_orbs")),
            "invoked_slots": list(col("inv_invoked_slots")),
            "invoke_cooldown": float(col("inv_invoke_cooldown")),
            "spell_cooldowns": list(col("inv_spell_cooldowns")),
            "items": inv_items,
            "ability_points": 0,
        },
        "courier": courier,
        "allies": allies,
        "enemies": enemies,
        "forge_spirits": forge_spirits,
        "ally_creeps": ally_creeps,
        "enemy_creeps": enemy_creeps,
        "ally_structures": ally_structures,
        "enemy_structures": enemy_structures,
        "projectiles": projs,
        "runes": runes,
        "ally_wards": wards,
    }


def _assert_actions_legal(tokens: list[int], ctx) -> None:
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        i += 1
        if tok in (PAD_ID, BOS_ID, EOS_ID) or (3 <= tok <= 7):
            continue
        if tok in (8, 9, 10, 11):
            i += 2
        elif tok == ACTION_ATTACK_TARGET:
            tgt = tokens[i]
            i += 1
            assert tgt in ctx.attackable_slots, f"Illegal AttackTarget {tgt}"
        elif tok in (ACTION_CAST_NO_TARGET, 17):
            subj = tokens[i]
            i += 1
            if SPELL_START <= subj <= SPELL_START + 9:
                assert (subj - SPELL_START) in ctx.invoked_ready_spells
            elif ITEM_START <= subj <= ITEM_START + 35:
                assert (subj - ITEM_START) in ctx.ready_items
        elif tok in (14, 15):
            i += 3
        elif tok == ACTION_CAST_TARGET:
            subj = tokens[i]
            tgt = tokens[i + 1]
            i += 2
            if SPELL_START <= subj <= SPELL_START + 9:
                assert (subj - SPELL_START) in ctx.invoked_ready_spells
            elif ITEM_START <= subj <= ITEM_START + 35:
                assert (subj - ITEM_START) in ctx.ready_items
            assert tgt in ctx.slot_to_entity
        elif tok == ACTION_BUY_ITEM:
            subj = tokens[i]
            i += 1
            assert ITEM_START <= subj < ITEM_START + 35
        elif tok == ACTION_UPGRADE_ABILITY:
            subj = tokens[i]
            i += 1
            assert ctx.ability_points > 0
            assert (
                (ORB_START <= subj <= ORB_START + 2 and (subj - ORB_START) in ctx.upgradable_orb_indices)
                or (subj == INVOKE_ID and ctx.upgradable_invoke)
                or (subj - 73 in ctx.upgradable_talent_slots)
            )


class ServePipelineTests(unittest.TestCase):
    def test_polar_and_minimap_coordinate_decoding(self) -> None:
        dx, dy = polar_to_delta(0, 0)
        self.assertGreater(dx, 0.0)
        self.assertGreater(dy, 0.0)
        self.assertAlmostEqual(math.hypot(dx, dy), 37.5, places=4)

        dx_far, dy_far = polar_to_delta(16, 15)  # ~180 deg + half bin, dist=4500+500
        self.assertLess(dx_far, -4500.0)
        self.assertAlmostEqual(math.hypot(dx_far, dy_far), 5000.0, places=3)

        wx, wy = minimap_to_world(0, 31)
        self.assertAlmostEqual(wx, -9000.0 + 0.5 * (18000.0 / 32.0), places=3)
        self.assertAlmostEqual(wy, -9000.0 + 31.5 * (18000.0 / 32.0), places=3)

    def test_live_state_encoder_matches_parquet_features(self) -> None:
        if not REAL_PARQUET.exists():
            self.skipTest(f"Missing real Parquet file: {REAL_PARQUET}")

        table = pq.read_table(REAL_PARQUET, columns=list(REQUIRED_PARQUET_COLUMNS)).slice(940, 20)
        enc = encode_table_features(table)

        # Row 5 inside this slice (~tick 945): active mid laning with creeps/enemies
        r = 5
        obs = _row_to_live_obs(table, r)
        live_enc = LiveStateEncoder()
        # Pre-pin enemy_mid_key to match row's enemies[0] just like Rust FogEnemyTracker did
        if obs["enemies"]:
            live_enc.enemy_mid_key = obs["enemies"][0]["hero_name"]

        live_batch, ctx = live_enc.encode_tick(obs)
        self.assertEqual(ctx.slot_to_entity[SELF_HERO_ID]["uid"], 1)

        compare_keys = (
            "rtg",
            "self_cont",
            "inv_active_orbs",
            "inv_invoked_slots",
            "inv_item_ids",
            "inv_item_cont",
            "inv_item_mask",
            "aegis_target_idx",
            "allies_cont",
            "allies_hero_ids",
            "allies_item_ids",
            "allies_mask",
            "enemies_cont",
            "enemies_hero_ids",
            "enemies_item_ids",
            "enemies_mask",
            "forge_cont",
            "forge_mask",
            "ally_creeps_cont",
            "ally_creeps_kinds",
            "ally_creeps_mask",
            "enemy_creeps_cont",
            "enemy_creeps_kinds",
            "enemy_creeps_mask",
            "ally_structs_cont",
            "ally_structs_kinds",
            "ally_structs_targets",
            "ally_structs_mask",
            "enemy_structs_cont",
            "enemy_structs_kinds",
            "enemy_structs_targets",
            "enemy_structs_mask",
            "proj_cont",
            "proj_targets",
            "proj_mask",
            "rune_cont",
            "rune_types",
            "rune_mask",
            "ward_cont",
            "ward_mask",
        )
        for key in compare_keys:
            expected = np.asarray(getattr(enc, key)[r], dtype=np.float32)
            actual = live_batch[key][0, 0].numpy().astype(np.float32)
            np.testing.assert_allclose(
                actual,
                expected,
                atol=5e-3,
                rtol=1e-3,
                err_msg=f"Mismatch in feature key '{key}'",
            )

    def test_cached_temporal_parity_and_checkpoint_rollout(self) -> None:
        if not REAL_PARQUET.exists() or not CHECKPOINT_PATH.exists():
            self.skipTest("Missing REAL_PARQUET or checkpoint5000.pt")

        table = pq.read_table(REAL_PARQUET, columns=list(REQUIRED_PARQUET_COLUMNS)).slice(940, 40)
        runner = InvokerPolicyRunner.from_checkpoint(
            CHECKPOINT_PATH,
            device="cpu",
            default_rtg=20.0,
            temperature=0.0,
            macro_assist=False,
            causal_debias=False,
        )

        # 1) Compare cached rolling hidden vector vs full uncached `encode_temporal_states` on 6 ticks
        raw_batches = []
        raw_actions = []
        latencies_ms = []
        for i in range(40):
            obs = _row_to_live_obs(table, i)
            obs["invoker"]["ability_points"] = 1 if i % 10 == 0 else 0
            obs["invoker"]["upgradable"] = ["invoker_exort", "invoker_wex"] if i % 10 == 0 else []

            single_b, ctx = runner.encoder.encode_tick(obs, default_rtg=20.0)
            if i < 6:
                raw_batches.append(single_b)

            t0 = time.perf_counter()
            res = runner.step(obs)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            tokens = res["tokens"]
            self.assertTrue(
                GrammarFSM.validate_sequence([BOS_ID, *tokens, EOS_ID]),
                f"FSM invalid at tick {i}: {tokens}",
            )
            _assert_actions_legal(tokens, ctx)
            for cmd in res["actions"]:
                self.assertIn("type", cmd)

            if i < 6:
                padded = list(tokens[: runner.cfg.max_phrase_len])
                while len(padded) < runner.cfg.max_phrase_len:
                    padded.append(PAD_ID)
                raw_actions.append(padded)

        # Check exact hidden-state parity on step index 5 (`k=6`) before sliding past 32
        runner_cmp = InvokerPolicyRunner(runner.model, torch.device("cpu"))
        with torch.inference_mode():
            for i in range(5):
                state_i = runner.model.spatial_encoder(raw_batches[i]).squeeze(0).squeeze(0)
                rtg_i = float(raw_batches[i]["rtg"][0, 0].item())
                act_i = runner_cmp._compute_action_summary_emb(raw_actions[i])
                from injoker_train.live_policy import RollingStep

                runner_cmp.history.append(RollingStep(rtg=rtg_i, state_emb=state_i, act_emb=act_i))
            state_5 = runner.model.spatial_encoder(raw_batches[5]).squeeze(0).squeeze(0)
            rtg_5 = float(raw_batches[5]["rtg"][0, 0].item())
            h_cached = runner_cmp.encode_cached_temporal_hidden(rtg_5, state_5)  # [1, D]

            # Full uncached forward over k=6 steps
            cat_batch = {
                k: torch.cat([b[k] for b in raw_batches], dim=1) for k in raw_batches[0].keys()
            }
            dummy_targets = torch.tensor([raw_actions[:-1] + [[PAD_ID] * runner.cfg.max_phrase_len]], dtype=torch.long)
            cat_batch["action_target"] = dummy_targets
            cat_batch["step_mask"] = torch.ones((1, 6), dtype=torch.bool)
            h_full = runner.model.encode_temporal_states(cat_batch)[:, -1, :]

            max_diff = float((h_cached - h_full).abs().max().item())
            self.assertLess(max_diff, 1e-4, f"Cached vs uncached hidden diff too large: {max_diff}")

        avg_ms = sum(latencies_ms[2:]) / max(1, len(latencies_ms[2:]))
        self.assertLess(avg_ms, 100.0, f"Inference too slow for live play: {avg_ms:.2f} ms/tick")

        # 2) Verify time rewind auto-resets history cleanly
        rewind_obs = _row_to_live_obs(table, 0)
        rewind_obs["game_time_sec"] = -80.0
        res_rw = runner.step(rewind_obs)
        self.assertEqual(res_rw["step"], 1)
        print(
            f"\n[BENCH] checkpoint5000.pt (18.6M CPU): steady avg={avg_ms:.2f} ms/tick | "
            f"hidden_diff={max_diff:.2e}"
        )

    def test_pregame_only_staging_no_rejoin_and_pure_model(self) -> None:
        if not CHECKPOINT_PATH.exists():
            self.skipTest("Missing checkpoint5000.pt")

        # 1) Pre-game at Radiant fountain -> moves to Mid Tier-1 (-1750, -1600), levels E, buys opening item, no history pollution
        runner = InvokerPolicyRunner.from_checkpoint(
            CHECKPOINT_PATH, device="cpu", default_rtg=20.0, temperature=0.0, macro_assist=True
        )
        fountain_obs = {
            "game_time_sec": -60.0,
            "is_daytime": True,
            "team_id": 0,
            "invoker": {
                "uid": 10,
                "x": -7000.0,
                "y": -6800.0,
                "z": 384.0,
                "facing_deg": 45.0,
                "hp": 620,
                "max_hp": 620,
                "mana": 300.0,
                "max_mana": 300.0,
                "attack_speed": 110.0,
                "attack_damage": 52,
                "armor": 2.0,
                "move_speed": 285,
                "level": 1,
                "xp": 0,
                "gold": 600,
                "net_worth": 600,
                "is_alive": True,
                "orb_levels": [0, 0, 0],
                "active_orbs": [],
                "invoked_slots": ["", ""],
                "ability_points": 1,
                "upgradable": ["invoker_quas", "invoker_wex", "invoker_exort"],
                "items": [],
            },
            "allies": [],
            "enemies": [],
            "forge_spirits": [],
            "ally_creeps": [],
            "enemy_creeps": [],
            "ally_structures": [],
            "enemy_structures": [],
            "projectiles": [],
            "runes": [],
            "ally_wards": [],
        }
        pre_res = runner.step(fountain_obs)
        self.assertEqual(pre_res["assist"], "pregame_mid")
        self.assertEqual(len(runner.history), 0)
        move_cmds = [a for a in pre_res["actions"] if a["type"] == "move_pos"]
        self.assertEqual(len(move_cmds), 1)
        self.assertLess(move_cmds[0]["x"], -1000.0)
        self.assertLess(move_cmds[0]["y"], -1000.0)
        self.assertTrue(
            any(a["type"] == "upgrade_ability" and a["ability"] == "invoker_exort" for a in pre_res["actions"])
        )
        self.assertTrue(
            any(a["type"] == "buy_item" and a["item"] == "item_tango" for a in pre_res["actions"])
        )

        # 2) Mid lane with creeps + enemy mid -> 100% Decision Transformer control (assist is None)
        mid_obs = {
            "game_time_sec": 45.0,
            "is_daytime": True,
            "team_id": 0,
            "invoker": {
                "uid": 10,
                "x": -800.0,
                "y": -800.0,
                "z": 128.0,
                "facing_deg": 45.0,
                "hp": 620,
                "max_hp": 620,
                "mana": 300.0,
                "max_mana": 300.0,
                "attack_speed": 110.0,
                "attack_damage": 55,
                "armor": 2.0,
                "move_speed": 285,
                "level": 2,
                "xp": 300,
                "gold": 400,
                "net_worth": 1000,
                "is_alive": True,
                "orb_levels": [1, 0, 1],
                "active_orbs": ["E", "E", "E"],
                "invoked_slots": ["invoker_sun_strike", ""],
                "ready_spells": ["invoker_sun_strike"],
                "ability_points": 0,
                "items": [],
            },
            "allies": [],
            "enemies": [
                {
                    "uid": 20,
                    "hero_name": "npc_dota_hero_kunkka",
                    "visible": True,
                    "fog_s": 0.0,
                    "x": -200.0,
                    "y": -200.0,
                    "z": 128.0,
                    "hp": 650,
                    "max_hp": 700,
                    "mana": 250,
                    "max_mana": 300,
                    "level": 2,
                    "is_alive": True,
                    "attack_damage": 58,
                    "move_speed": 310,
                    "armor": 3.0,
                    "items": [],
                }
            ],
            "forge_spirits": [],
            "ally_creeps": [{"uid": 101, "kind": 0, "x": -550.0, "y": -550.0, "z": 128.0, "hp": 300, "max_hp": 550}],
            "enemy_creeps": [{"uid": 201, "kind": 0, "x": -450.0, "y": -450.0, "z": 128.0, "hp": 60, "max_hp": 550}],
            "ally_structures": [],
            "enemy_structures": [],
            "projectiles": [],
            "runes": [],
            "ally_wards": [],
        }
        mid_res = runner.step(mid_obs)
        self.assertIsNone(mid_res["assist"])
        self.assertEqual(mid_res["actions"][0]["type"], "attack_target")

        # 3) Stranded at empty Top (-4500, +3500) OR respawned in Fountain at t=90s -> NO rejoin_mid assist!
        for tx, ty in ((-4500.0, 3500.0), (-7000.0, -6800.0)):
            post_obs = json.loads(json.dumps(mid_obs))
            post_obs["invoker"]["x"] = tx
            post_obs["invoker"]["y"] = ty
            post_obs["enemies"] = []
            post_obs["ally_creeps"] = []
            post_obs["enemy_creeps"] = []
            for k in range(30):
                post_obs["game_time_sec"] = 90.0 + k * 0.15
                res_k = runner.step(post_obs)
                self.assertIsNone(res_k["assist"])

        # 4) --pure-model (macro_assist=False) bypasses even pre-game staging
        pure_runner = InvokerPolicyRunner.from_checkpoint(
            CHECKPOINT_PATH, device="cpu", default_rtg=20.0, temperature=0.0, macro_assist=False
        )
        pure_pre = pure_runner.step(fountain_obs)
        self.assertIsNone(pure_pre["assist"])

    def test_causal_debias_breaks_facing_shortcut_and_tower_dive(self) -> None:
        if not CHECKPOINT_PATH.exists():
            self.skipTest("Missing checkpoint5000.pt")

        runner = InvokerPolicyRunner.from_checkpoint(
            CHECKPOINT_PATH,
            device="cpu",
            default_rtg=20.0,
            temperature=0.0,
            macro_assist=False,
            causal_debias=True,
            debias_angles=4,
        )

        def make_tower_obs(facing_deg: float) -> dict:
            return {
                "game_time_sec": 45.0,
                "is_daytime": True,
                "team_id": 0,
                "ally_glyph_cooldown": 0.0,
                "roshan_time_since_died": -1.0,
                "aegis_holder_uid": -1,
                "invoker": {
                    "uid": 10,
                    "x": 600.0,
                    "y": 600.0,
                    "z": 128.0,
                    "facing_deg": facing_deg,
                    "hp": 180,
                    "max_hp": 600,
                    "mana": 300.0,
                    "max_mana": 300.0,
                    "attack_speed": 115.0,
                    "attack_damage": 56,
                    "armor": 2.0,
                    "move_speed": 280,
                    "level": 2,
                    "xp": 250,
                    "gold": 150,
                    "net_worth": 650,
                    "last_hits": 2,
                    "denies": 0,
                    "kills": 0,
                    "deaths": 0,
                    "assists": 0,
                    "is_alive": True,
                    "respawn_time_sec": 0.0,
                    "is_attacking": False,
                    "status_flags": 0,
                    "orb_levels": [1, 0, 1],
                    "active_orbs": ["Q", "Q", "Q"],
                    "invoked_slots": ["invoker_sun_strike", ""],
                    "invoke_cooldown": 0.0,
                    "invoke_ready": False,
                    "spell_cooldowns": {},
                    "ready_spells": ["invoker_sun_strike"],
                    "ability_points": 0,
                    "upgradable": [],
                    "items": [
                        {"slot": 15, "name": "item_tpscroll", "cooldown": 0.0, "charges": 1, "is_ready": True, "mana_cost": 75}
                    ],
                },
                "courier": {"present": True, "x": -6900.0, "y": -6400.0, "z": 384.0, "is_alive": True, "delivery_state": 0},
                "allies": [],
                "enemies": [
                    {
                        "uid": 15,
                        "hero_name": "npc_dota_hero_kunkka",
                        "visible": True,
                        "fog_s": 0.0,
                        "x": 200.0,
                        "y": 200.0,
                        "z": 128.0,
                        "facing_deg": 225.0,
                        "hp": 650,
                        "max_hp": 650,
                        "mana": 300,
                        "max_mana": 300,
                        "attack_damage": 60,
                        "move_speed": 300,
                        "level": 2,
                        "is_alive": True,
                        "armor": 3.0,
                        "is_attacking": False,
                        "status_flags": 0,
                        "items": [],
                    }
                ],
                "forge_spirits": [],
                "ally_creeps": [],
                "enemy_creeps": [],
                "ally_structures": [
                    {"uid": 400, "kind": 0, "tier": 1, "x": -1234.0, "y": -1232.0, "z": 128.0, "hp": 1800, "max_hp": 1800, "is_alive": True, "visible": True, "invulnerable": False, "target_uid": -1},
                ],
                "enemy_structures": [
                    {"uid": 500, "kind": 0, "tier": 1, "x": 832.0, "y": 848.0, "z": 128.0, "hp": 1800, "max_hp": 1800, "is_alive": True, "visible": True, "invulnerable": False, "target_uid": 10},
                ],
                "projectiles": [],
                "runes": [],
                "ally_wards": [],
            }

        res_ne = runner.step(make_tower_obs(45.0))
        res_sw = runner.step(make_tower_obs(225.0))
        self.assertEqual(res_ne["phrase"], res_sw["phrase"])
        move_cmds = [a for a in res_ne["actions"] if a["type"] in ("move_pos", "attack_move")]
        self.assertTrue(move_cmds, f"Expected move retreat from Dire T1, got {res_ne['phrase']}")
        old_dist = math.hypot(600.0 - 832.0, 600.0 - 848.0)
        new_dist = math.hypot(move_cmds[0]["x"] - 832.0, move_cmds[0]["y"] - 848.0)
        self.assertGreater(new_dist, old_dist, f"Bot moved toward Dire T1 instead of away: {move_cmds[0]}")

        # Benchmark steady-state CPU latency of causal_debias=True (debias_angles=4)
        obs = make_tower_obs(45.0)
        latencies_ms = []
        for i in range(22):
            obs["game_time_sec"] = 46.0 + i * 0.15
            t0 = time.perf_counter()
            runner.step(obs)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        avg_ms = sum(latencies_ms[2:]) / len(latencies_ms[2:])
        self.assertLess(avg_ms, 80.0, f"Debiased inference too slow on CPU: {avg_ms:.2f} ms/tick")
        print(f"\n[BENCH] causal_debias=True (ang=4, CPU): avg={avg_ms:.2f} ms/tick | phrase={res_ne['phrase']}")

    def test_enemy_structure_attack_legality_gating(self) -> None:
        enc = LiveStateEncoder()
        tok_t1 = ENEMY_STRUCTURE_START + 0

        def make_struct_obs(inv_x: float, inv_y: float, *, visible: bool, invulnerable: bool) -> dict:
            return {
                "game_time_sec": 30.0,
                "is_daytime": True,
                "team_id": 0,
                "invoker": {"uid": 10, "x": inv_x, "y": inv_y, "z": 128.0, "hp": 600, "max_hp": 600, "is_alive": True},
                "allies": [],
                "enemies": [],
                "forge_spirits": [],
                "ally_creeps": [],
                "enemy_creeps": [],
                "ally_structures": [],
                "enemy_structures": [
                    {
                        "uid": 500,
                        "kind": 0,
                        "tier": 1,
                        "x": 832.0,
                        "y": 848.0,
                        "z": 128.0,
                        "hp": 1800,
                        "max_hp": 1800,
                        "is_alive": True,
                        "visible": visible,
                        "invulnerable": invulnerable,
                        "target_uid": -1,
                    }
                ],
                "projectiles": [],
                "runes": [],
                "ally_wards": [],
            }

        _, ctx_far = enc.encode_tick(make_struct_obs(-1400.0, -1400.0, visible=True, invulnerable=False))
        self.assertNotIn(tok_t1, ctx_far.attackable_slots)

        _, ctx_fog = enc.encode_tick(make_struct_obs(200.0, 200.0, visible=False, invulnerable=False))
        self.assertNotIn(tok_t1, ctx_fog.attackable_slots)

        _, ctx_invuln = enc.encode_tick(make_struct_obs(200.0, 200.0, visible=True, invulnerable=True))
        self.assertNotIn(tok_t1, ctx_invuln.attackable_slots)

        _, ctx_near = enc.encode_tick(make_struct_obs(200.0, 200.0, visible=True, invulnerable=False))
        self.assertIn(tok_t1, ctx_near.attackable_slots)

    def test_http_server_roundtrip(self) -> None:
        cfg = ModelConfig.from_preset("small", context_len=8)
        runner = InvokerPolicyRunner(InvokerDecisionTransformer(cfg), torch.device("cpu"))
        server = create_server(runner, host="127.0.0.1", port=0, checkpoint_name="unit_small.pt", quiet=True)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(health["ok"])
                self.assertEqual(health["checkpoint"], "unit_small.pt")

            obs = {
                "game_time_sec": 12.5,
                "is_daytime": True,
                "team_id": 0,
                "invoker": {
                    "uid": 1,
                    "x": -500.0,
                    "y": -500.0,
                    "z": 128.0,
                    "hp": 620,
                    "max_hp": 620,
                    "mana": 300.0,
                    "max_mana": 300.0,
                    "orb_levels": [1, 0, 1],
                    "active_orbs": ["E", "E", "E"],
                    "invoked_slots": ["invoker_sun_strike", ""],
                    "ready_spells": ["invoker_sun_strike"],
                },
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/tick",
                data=json.dumps(obs).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["step"], 1)
                self.assertIn("actions", body)
                self.assertIn("phrase", body)
                self.assertIn("latency_ms", body)

            req_rst = urllib.request.Request(
                f"http://127.0.0.1:{port}/reset", data=b"{}", method="POST"
            )
            with urllib.request.urlopen(req_rst, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(runner.tick_count, 0)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
