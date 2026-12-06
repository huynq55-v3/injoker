"""Unit & real-Parquet alignment tests for `injoker_train` (schema_version=2, vocab=247)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from injoker_train.dataset import (
    InvokerTrajectoryDataset,
    create_dataloaders,
    load_episodes,
    split_match_ids,
)
from injoker_train.eval import evaluate_model, format_eval_report
from injoker_train.features import (
    FEATURE_DIMS,
    FORBIDDEN_STATE_COLUMNS,
    REQUIRED_PARQUET_COLUMNS,
    encode_table_features,
    unpack_status_flags,
    validate_parquet_schema,
)
from injoker_train.loss import WeightedActionLoss, build_token_loss_weights
from injoker_train.model import InvokerDecisionTransformer, ModelConfig
from injoker_train.tokens import (
    ACTION_CAST_TARGET,
    ACTION_MOVE_POSITION,
    BOS_ID,
    DELAY_TOKEN_IDS,
    EOS_ID,
    INVOKE_ID,
    PAD_ID,
    SPELL_START,
    TARGET_START,
    VOCAB_SIZE,
    GrammarFSM,
    GrammarState,
    decode_phrase,
    target_token_to_embed_idx,
    token_id_to_name,
)

REAL_PARQUET = Path(__file__).resolve().parents[2] / "data" / "match_9123586091.parquet"


class PipelineAlignmentTests(unittest.TestCase):
    def test_vocab_fsm_and_target_mapping(self) -> None:
        # Bijective bounds & FSM validation
        self.assertEqual(VOCAB_SIZE, 247)
        valid_seq = [BOS_ID, ACTION_CAST_TARGET, SPELL_START, TARGET_START + 5, EOS_ID]
        self.assertTrue(GrammarFSM.validate_sequence(valid_seq))
        # CastTarget followed immediately by Target without Spell/Item must fail
        invalid_seq = [BOS_ID, ACTION_CAST_TARGET, TARGET_START + 5, EOS_ID]
        self.assertFalse(GrammarFSM.validate_sequence(invalid_seq))

        mask_init = GrammarFSM.valid_token_mask(GrammarState.EXPECT_ACTION_OR_WAIT)
        self.assertTrue(bool(mask_init[ACTION_CAST_TARGET]))
        self.assertFalse(bool(mask_init[TARGET_START]))

        mapped = target_token_to_embed_idx(np.array([-1, 0, 193, 205, 246, 999]))
        np.testing.assert_array_equal(mapped, np.array([0, 0, 1, 13, 54, 0]))

        # All 247 vocabulary IDs map to unique human-readable Dota 2 token names
        decoded_all = [token_id_to_name(i) for i in range(VOCAB_SIZE)]
        self.assertEqual(len(set(decoded_all)), VOCAB_SIZE)
        self.assertEqual(
            decode_phrase([BOS_ID, ACTION_CAST_TARGET, SPELL_START, TARGET_START + 5, EOS_ID, PAD_ID]),
            ["CastTarget", "Spell:ColdSnap", "Target:EnemyHero(0)"],
        )

    def test_status_flags_unpacking_and_loss_weights(self) -> None:
        # Bit 0 (stunned) + Bit 5 (magic immune) = 1 + 32 = 33
        bits = np.array([0, 33, 1023], dtype=np.int64)
        unpacked = unpack_status_flags(bits)
        self.assertEqual(unpacked.shape, (3, 10))
        self.assertEqual(unpacked[1, 0], 1.0)
        self.assertEqual(unpacked[1, 5], 1.0)
        self.assertEqual(float(unpacked[1].sum()), 2.0)
        self.assertEqual(float(unpacked[2].sum()), 10.0)

        w = build_token_loss_weights(
            combat_spell_weight=4.0,
            invoke_weight=5.0,
            attack_target_weight=3.5,
            target_weight=4.0,
        )
        self.assertEqual(float(w[PAD_ID]), 0.0)
        self.assertEqual(float(w[DELAY_TOKEN_IDS[0]]), 1.0)
        self.assertEqual(float(w[ACTION_MOVE_POSITION]), 1.0)
        self.assertEqual(float(w[INVOKE_ID]), 5.0)
        self.assertEqual(float(w[SPELL_START]), 4.0)
        self.assertEqual(float(w[TARGET_START]), 4.0)

    def test_match_id_split_rejects_single_match_by_default_and_is_disjoint(self) -> None:
        with self.assertRaises(ValueError):
            split_match_ids([9123586091], val_ratio=0.1, allow_single_match=False)

        ids = [100 + i for i in range(100)]
        train_ids, val_ids = split_match_ids(ids, val_ratio=0.1, seed=42)
        self.assertEqual(len(train_ids), 90)
        self.assertEqual(len(val_ids), 10)
        self.assertTrue(set(train_ids).isdisjoint(val_ids))
        self.assertEqual(set(train_ids) | set(val_ids), set(ids))

    def test_model_base_preset_in_10m_to_25m_range(self) -> None:
        cfg = ModelConfig.from_preset("base", context_len=32)
        model = InvokerDecisionTransformer(cfg)
        n_params = model.count_parameters()
        self.assertGreaterEqual(n_params, 10_000_000)
        self.assertLessEqual(n_params, 25_000_000)

    def test_real_parquet_v2_alignment_fsm_anti_leakage_and_multishard_split(self) -> None:
        if not REAL_PARQUET.exists():
            self.skipTest(f"Real Parquet fixture missing: {REAL_PARQUET}")

        # 1) Verify schema v2 columns & anti-leakage filter
        table = pq.read_table(REAL_PARQUET, columns=list(REQUIRED_PARQUET_COLUMNS))
        validate_parquet_schema(table)
        for bad in FORBIDDEN_STATE_COLUMNS:
            self.assertNotIn(bad, table.column_names)

        # Reject if someone attempts to pass a reward column into encoder
        full_table = pq.read_table(REAL_PARQUET)
        with self.assertRaises(ValueError):
            encode_table_features(full_table)

        # 2) Check exact continuous dims vs FeatureDims and finite values
        enc = encode_table_features(table)
        self.assertEqual(enc.self_cont.shape[1], FEATURE_DIMS.self_cont)
        self.assertEqual(enc.inv_item_cont.shape[2], FEATURE_DIMS.inv_item_cont)
        self.assertEqual(enc.allies_cont.shape[2], FEATURE_DIMS.ally_cont)
        self.assertEqual(enc.enemies_cont.shape[2], FEATURE_DIMS.enemy_cont)
        self.assertEqual(enc.forge_cont.shape[2], FEATURE_DIMS.forge_cont)
        self.assertEqual(enc.ally_creeps_cont.shape[2], FEATURE_DIMS.creep_cont)
        self.assertEqual(enc.enemy_creeps_cont.shape[2], FEATURE_DIMS.creep_cont)
        self.assertEqual(enc.ally_structs_cont.shape[2], FEATURE_DIMS.struct_cont)
        self.assertEqual(enc.enemy_structs_cont.shape[2], FEATURE_DIMS.struct_cont)
        self.assertEqual(enc.proj_cont.shape[2], FEATURE_DIMS.proj_cont)
        self.assertEqual(enc.rune_cont.shape[2], FEATURE_DIMS.rune_cont)
        self.assertEqual(enc.ward_cont.shape[2], FEATURE_DIMS.ward_cont)

        self.assertTrue(np.all(np.isfinite(enc.self_cont)))
        self.assertTrue(np.all(np.isfinite(enc.enemies_cont)))
        self.assertTrue(np.all(np.isfinite(enc.rtg)))

        # Verify 100% of real replay action phrases obey GrammarFSM
        col = table.column("action_token_ids").combine_chunks()
        for row_tokens in col.to_pylist():
            self.assertTrue(GrammarFSM.validate_sequence([BOS_ID, *row_tokens, EOS_ID]))

        # 3) Multi-shard match_id split check using temporary synthetic 2-match shards
        t1 = table.slice(0, 128)
        t2_base = table.slice(128, 128)
        mid2 = pa.array([9999999999] * 128, type=pa.uint64())
        step2 = pa.array(list(range(128)), type=pa.uint32())
        idx_mid = t2_base.schema.get_field_index("match_id")
        idx_step = t2_base.schema.get_field_index("step_idx")
        t2 = t2_base.set_column(idx_mid, "match_id", mid2).set_column(idx_step, "step_idx", step2)

        with tempfile.TemporaryDirectory() as tmpdir:
            pq.write_table(t1, Path(tmpdir) / "shard_00000.parquet")
            pq.write_table(t2, Path(tmpdir) / "shard_00001.parquet")
            train_loader, val_loader, info = create_dataloaders(
                tmpdir, context_len=32, train_stride=16, val_stride=32, batch_size=2, val_ratio=0.5
            )
            self.assertEqual(info["num_matches"], 2)
            self.assertTrue(set(info["train_match_ids"]).isdisjoint(info["val_match_ids"]))
            self.assertGreater(len(train_loader), 0)
            self.assertGreater(len(val_loader), 0)

        # 4) Forward + backward check on real replay batch (including active mid-lane slice)
        episodes = load_episodes(REAL_PARQUET)
        ds = InvokerTrajectoryDataset(episodes, list(episodes.keys()), context_len=32, stride=32)
        loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)
        # Window 29 covers ticks ~928..960 (active laning with creeps/spells/targets)
        mid_batch = torch.utils.data.default_collate([ds[29], ds[30]])

        cfg = ModelConfig.from_preset("small", context_len=32)
        model = InvokerDecisionTransformer(cfg)
        criterion = WeightedActionLoss()

        logits = model(mid_batch)
        self.assertEqual(tuple(logits.shape), (2, 32, cfg.max_phrase_len, VOCAB_SIZE))
        self.assertTrue(torch.all(torch.isfinite(logits)))

        loss = criterion(logits, mid_batch["action_target"], mid_batch["step_mask"])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.all(torch.isfinite(param.grad)), f"Non-finite grad in {name}")

        # Verify padded short-match window produces zero NaNs as well
        short_ep = {
            k: v[:10] for k, v in episodes[9123586091].data.items()
        }
        from injoker_train.dataset import MatchEpisode

        short_ds = InvokerTrajectoryDataset(
            {9123586091: MatchEpisode(match_id=9123586091, length=10, data=short_ep)},
            [9123586091],
            context_len=32,
            stride=32,
        )
        pad_batch = torch.utils.data.default_collate([short_ds[0]])
        self.assertEqual(int(pad_batch["step_mask"].sum().item()), 10)
        pad_logits = model(pad_batch)
        self.assertTrue(torch.all(torch.isfinite(pad_logits)))

        # Evaluate full Tier-1 diagnostics across active combat/target windows
        eval_ds = torch.utils.data.Subset(ds, list(range(25, 45)))
        eval_loader = torch.utils.data.DataLoader(eval_ds, batch_size=4, shuffle=False)
        metrics = evaluate_model(
            model,
            eval_loader,
            criterion,
            device=torch.device("cpu"),
            rtg_probe_batches=2,
            qualitative_per_group=4,
        )
        self.assertGreater(metrics.total_tokens, 0)
        self.assertGreater(metrics.combat_spell_tokens, 0)
        self.assertGreater(metrics.target_tokens, 0)
        self.assertGreaterEqual(metrics.overall_top3_acc, metrics.overall_token_acc)
        self.assertGreaterEqual(metrics.combat_spell_top3_acc, metrics.combat_spell_token_acc)
        self.assertGreaterEqual(metrics.target_top3_acc, metrics.target_token_acc)

        self.assertIsNotNone(metrics.action_dist)
        assert metrics.action_dist is not None
        self.assertAlmostEqual(sum(metrics.action_dist.human_pct.values()), 1.0, places=4)
        self.assertAlmostEqual(sum(metrics.action_dist.model_pct.values()), 1.0, places=4)

        self.assertIsNotNone(metrics.rtg_sensitivity)
        assert metrics.rtg_sensitivity is not None
        self.assertGreater(metrics.rtg_sensitivity.probe_steps, 0)
        self.assertTrue(np.isfinite(metrics.rtg_sensitivity.tv_shift))

        cats = {q.category for q in metrics.qualitative_samples}
        self.assertEqual(cats, {"combat_spell", "target_lasthit"})
        report = format_eval_report(metrics, header="TEST EVAL", include_qualitative=True)
        self.assertIn("[TEST EVAL DIST]", report)
        self.assertIn("[TEST EVAL RTG ]", report)
        self.assertIn("[TEST EVAL QUALITATIVE]", report)
        self.assertEqual(len(loader) > 0, True)


if __name__ == "__main__":
    unittest.main()
