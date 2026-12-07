"""Offline evaluation diagnostics: Top-1/Top-3 accuracies, Action Distribution, RTG sensitivity, and Qualitative frames."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from injoker_train.dataset import create_dataloaders
from injoker_train.features import RTG_SCALE
from injoker_train.loss import WeightedActionLoss
from injoker_train.model import SELF_FACING_SLICE, InvokerDecisionTransformer, ModelConfig
from injoker_train.tokens import (
    ACTION_ATTACK_MOVE,
    ACTION_ATTACK_TARGET,
    ACTION_MOVE_POSITION,
    POLAR_ANGLE_END,
    POLAR_ANGLE_START,
    CAST_ACTION_TYPE_IDS,
    COMBAT_SPELL_TOKEN_IDS,
    DELAY_END,
    DELAY_START,
    EOS_ID,
    INVOKE_ID,
    MOVE_TOKEN_IDS,
    ORB_NAMES,
    PAD_ID,
    SPELL_NAMES,
    TARGET_END,
    TARGET_START,
    TARGET_TOKEN_IDS,
    VOCAB_SIZE,
    GrammarFSM,
    GrammarState,
    decode_phrase,
    token_id_to_name,
)

_BUCKET_NAMES: tuple[str, ...] = ("wait", "move", "attack", "cast", "other")
_AGGRO_IDS: tuple[int, ...] = (ACTION_ATTACK_MOVE, ACTION_ATTACK_TARGET, *CAST_ACTION_TYPE_IDS)
_PASSIVE_IDS: tuple[int, ...] = (*range(DELAY_START, DELAY_END + 1), *MOVE_TOKEN_IDS)
_LOG1P_600 = float(math.log1p(600.0))


@dataclass(frozen=True)
class ActionDistribution:
    human_steps: int
    model_steps: int
    human_pct: dict[str, float]
    model_pct: dict[str, float]
    human_invoke_per_1k: float
    model_invoke_per_1k: float
    raw_non_action_pos0_pct: float
    tv_distance: float
    mode_collapse_warning: bool


@dataclass(frozen=True)
class RtgSensitivity:
    low_rtg_raw: float
    high_rtg_raw: float
    probe_steps: int
    tv_shift: float
    kl_shift: float
    aggro_prob_delta: float
    passive_prob_delta: float
    low_sensitivity_warning: bool


@dataclass(frozen=True)
class QualitativeFrame:
    category: str  # "combat_spell" | "target_lasthit"
    game_time_sec: float
    team: str
    state_summary: str
    human_phrase: list[str]
    top3_by_pos: list[tuple[int, list[tuple[str, float]]]]


@dataclass(frozen=True)
class MoveAngleProbe:
    """Live-regime (K=1) MovePosition angle accuracy (32 bins): real facing vs. uniformly random facing.

    The `random facing` numbers are what matters for live play: a model that only copies its own
    facing (checkpoint5000) drops to chance there (mean err ~8 bins, within+-1 ~9%).
    """

    moves: int
    real_mean_err: float
    real_within1: float
    blind_mean_err: float
    blind_within1: float
    blind_within3: float


def _angle_bin_errors(logits: torch.Tensor, targets: torch.Tensor, move_mask: torch.Tensor) -> torch.Tensor:
    """Circular bin error between predicted and human PolarAngle at phrase pos 1 for MovePosition steps."""
    pred = logits[:, :, 1, POLAR_ANGLE_START : POLAR_ANGLE_END + 1].argmax(dim=-1)
    human = (targets[:, :, 1] - POLAR_ANGLE_START).clamp(0, POLAR_ANGLE_END - POLAR_ANGLE_START)
    n_bins = POLAR_ANGLE_END - POLAR_ANGLE_START + 1
    d = (pred - human).abs()
    d = torch.minimum(d, n_bins - d)
    return d[move_mask].float()


@dataclass(frozen=True)
class EvalMetrics:
    val_loss: float
    overall_token_acc: float
    combat_spell_token_acc: float
    target_token_acc: float
    total_tokens: int
    combat_spell_tokens: int
    target_tokens: int
    overall_top3_acc: float = 0.0
    combat_spell_top3_acc: float = 0.0
    target_top3_acc: float = 0.0
    action_dist: ActionDistribution | None = None
    move_angle: MoveAngleProbe | None = None
    rtg_sensitivity: RtgSensitivity | None = None
    qualitative_samples: list[QualitativeFrame] = field(default_factory=list)


def move_batch_to_device(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    non_blocking = device.type == "cuda"
    return {k: v.to(device, non_blocking=non_blocking) for k, v in batch.items()}


def _build_group_lookup(token_ids: tuple[int, ...], device: torch.device) -> torch.Tensor:
    table = torch.zeros(VOCAB_SIZE, dtype=torch.bool, device=device)
    for tid in token_ids:
        table[tid] = True
    return table


def _build_opening_bucket_table(device: torch.device) -> torch.Tensor:
    lut = torch.full((VOCAB_SIZE,), 4, dtype=torch.long, device=device)
    for tid in range(DELAY_START, DELAY_END + 1):
        lut[tid] = 0
    for tid in MOVE_TOKEN_IDS:
        lut[tid] = 1
    lut[ACTION_ATTACK_MOVE] = 2
    lut[ACTION_ATTACK_TARGET] = 2
    for tid in CAST_ACTION_TYPE_IDS:
        lut[tid] = 3
    return lut


def _summarize_step_state(batch_cpu: dict[str, torch.Tensor], b: int, t: int) -> tuple[float, str, str]:
    sc = batch_cpu["self_cont"][b, t].numpy()
    sec = float(sc[0] * 3600.0)
    team = "Dire" if sc[2] > 0.5 else "Radiant"
    hp_pct = int(round(float(sc[11]) * 100.0))
    mp_pct = int(round(float(sc[14]) * 100.0))
    lvl = int(round(float(sc[21]) * 30.0))

    orbs_raw = batch_cpu["inv_active_orbs"][b, t].tolist()
    orbs = "".join(ORB_NAMES[o - 1] if 1 <= o <= 3 else "-" for o in orbs_raw)

    df_raw = batch_cpu["inv_invoked_slots"][b, t].tolist()
    df = [SPELL_NAMES[s - 1] if 1 <= s <= 10 else "Empty" for s in df_raw]

    parts = [f"Invoker(L{lvl} HP:{hp_pct}% MP:{mp_pct}% Orbs:{orbs} DF:[{df[0]},{df[1]}])"]

    enemy_mid = batch_cpu["enemies_cont"][b, t, 0].numpy()
    if enemy_mid[0] > 0.5:
        vis = enemy_mid[1] > 0.5
        e_hp = int(round(float(enemy_mid[10]) * 100.0))
        if vis:
            parts.append(f"EnemyMid(vis HP:{e_hp}%)")
        else:
            fog_s = math.expm1(float(enemy_mid[2]) * _LOG1P_600)
            parts.append(f"EnemyMid(fog:{fog_s:.1f}s HP:{e_hp}%)")

    ec = batch_cpu["enemy_creeps_cont"][b, t].numpy()
    alive_idx = np.flatnonzero(ec[:, 0] > 0.5)
    if len(alive_idx) > 0:
        min_slot = int(alive_idx[np.argmin(ec[alive_idx, 6])])
        min_hp_pct = int(round(float(ec[min_slot, 6]) * 100.0))
        parts.append(f"EnemyCreeps(n={len(alive_idx)}, lowest=EnemyCreep({min_slot})@{min_hp_pct}%)")

    sign = "-" if sec < 0 else ""
    abs_sec = abs(int(round(sec)))
    mm, ss = divmod(abs_sec, 60)
    time_label = f"{sign}{mm:02d}:{ss:02d}"
    return sec, team, f"{time_label} [{team}] " + " | ".join(parts)


def _extract_top3(
    logits_row: torch.Tensor, fsm_mask: np.ndarray | None = None
) -> list[tuple[str, float]]:
    row = logits_row.float()
    if fsm_mask is not None:
        mask_t = torch.from_numpy(fsm_mask).to(device=row.device)
        row = row.masked_fill(~mask_t, float("-inf"))
    probs = F.softmax(row, dim=-1)
    vals, idxs = torch.topk(probs, k=3, dim=-1)
    return [(token_id_to_name(int(i)), float(p)) for i, p in zip(idxs.tolist(), vals.tolist())]


@torch.no_grad()
def measure_rtg_sensitivity(
    model: InvokerDecisionTransformer,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    low_rtg_raw: float = -25.0,
    high_rtg_raw: float = 50.0,
    max_batches: int = 4,
) -> RtgSensitivity | None:
    """Compares opening-token probabilities on identical states under low vs high RTG."""
    was_training = model.training
    model.eval()

    low_val = float(math.asinh(low_rtg_raw / RTG_SCALE))
    high_val = float(math.asinh(high_rtg_raw / RTG_SCALE))

    aggro_idx = torch.tensor(_AGGRO_IDS, dtype=torch.long, device=device)
    passive_idx = torch.tensor(_PASSIVE_IDS, dtype=torch.long, device=device)

    tv_sum = 0.0
    kl_sum = 0.0
    aggro_delta_sum = 0.0
    passive_delta_sum = 0.0
    probe_steps = 0

    autocast_ctx = (
        torch.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else nullcontext()
    )

    for b_idx, raw_batch in enumerate(loader):
        if b_idx >= max_batches:
            break
        batch = move_batch_to_device(raw_batch, device)
        step_mask = batch["step_mask"]
        n_steps = int(step_mask.sum().item())
        if n_steps == 0:
            continue

        rtg_shape = batch["rtg"].shape
        batch_low = dict(batch)
        batch_low["rtg"] = torch.full(rtg_shape, low_val, dtype=batch["rtg"].dtype, device=device)
        batch_high = dict(batch)
        batch_high["rtg"] = torch.full(rtg_shape, high_val, dtype=batch["rtg"].dtype, device=device)

        with autocast_ctx:
            logits_low = model(batch_low)[:, :, 0, :]  # [B, K, V]
            logits_high = model(batch_high)[:, :, 0, :]

        p_low = F.softmax(logits_low.float(), dim=-1)[step_mask]  # [M, V]
        p_high = F.softmax(logits_high.float(), dim=-1)[step_mask]

        tv = 0.5 * torch.abs(p_high - p_low).sum(dim=-1)
        kl = (p_high * ((p_high + 1e-8).log() - (p_low + 1e-8).log())).sum(dim=-1)
        aggro_delta = p_high[:, aggro_idx].sum(dim=-1) - p_low[:, aggro_idx].sum(dim=-1)
        passive_delta = p_high[:, passive_idx].sum(dim=-1) - p_low[:, passive_idx].sum(dim=-1)

        tv_sum += float(tv.sum().item())
        kl_sum += float(kl.sum().item())
        aggro_delta_sum += float(aggro_delta.sum().item())
        passive_delta_sum += float(passive_delta.sum().item())
        probe_steps += n_steps

    if was_training:
        model.train()

    if probe_steps == 0:
        return None

    mean_tv = tv_sum / probe_steps
    return RtgSensitivity(
        low_rtg_raw=low_rtg_raw,
        high_rtg_raw=high_rtg_raw,
        probe_steps=probe_steps,
        tv_shift=mean_tv,
        kl_shift=kl_sum / probe_steps,
        aggro_prob_delta=aggro_delta_sum / probe_steps,
        passive_prob_delta=passive_delta_sum / probe_steps,
        low_sensitivity_warning=mean_tv < 0.005,
    )


@torch.no_grad()
def evaluate_model(
    model: InvokerDecisionTransformer,
    loader: DataLoader,
    criterion: WeightedActionLoss,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    max_batches: int | None = None,
    rtg_probe_batches: int = 4,
    qualitative_per_group: int = 0,
    facing_probe_batches: int = 50,
) -> EvalMetrics:
    """Computes Tier-1 offline metrics: loss, Top-1/Top-3 accuracies, action distribution,
    RTG sensitivity probe, and optional qualitative frame comparisons."""
    was_training = model.training
    model.eval()

    combat_lookup = _build_group_lookup(COMBAT_SPELL_TOKEN_IDS, device)
    target_lookup = _build_group_lookup(TARGET_TOKEN_IDS, device)
    bucket_lut = _build_opening_bucket_table(device)

    loss_sum = 0.0
    valid_batches = 0
    total_correct = 0
    total_top3_correct = 0
    total_tokens = 0
    combat_correct = 0
    combat_top3_correct = 0
    combat_tokens = 0
    target_correct = 0
    target_top3_correct = 0
    target_tokens = 0

    human_bucket_counts = torch.zeros(len(_BUCKET_NAMES), dtype=torch.long, device=device)
    model_bucket_counts = torch.zeros(len(_BUCKET_NAMES), dtype=torch.long, device=device)
    pos0_open_mask = torch.from_numpy(
        GrammarFSM.valid_token_mask(GrammarState.EXPECT_ACTION_OR_WAIT)
    ).to(device=device)
    pos0_open_mask[EOS_ID] = False  # every real step emits an action/delay at pos 0

    human_steps = 0
    raw_non_action_pos0 = 0
    human_invoke_count = 0
    model_invoke_count = 0

    real_errs: list[torch.Tensor] = []
    blind_errs: list[torch.Tensor] = []
    probe_gen = torch.Generator(device="cpu").manual_seed(1234)

    combat_samples: list[QualitativeFrame] = []
    target_samples: list[QualitativeFrame] = []

    autocast_ctx = (
        torch.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else nullcontext()
    )

    for b_idx, batch_raw in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        batch = move_batch_to_device(batch_raw, device)
        with autocast_ctx:
            logits = model(batch)
            loss = criterion(logits, batch["action_target"], batch["step_mask"])

        step_mask = batch["step_mask"]
        targets = batch["action_target"].masked_fill(~step_mask.unsqueeze(-1), PAD_ID)
        valid_mask = targets != PAD_ID
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            continue

        loss_sum += float(loss.item())
        valid_batches += 1

        top3 = logits.topk(3, dim=-1).indices  # [B, K, L, 3]
        preds = top3[..., 0]
        correct = (preds == targets) & valid_mask
        correct_top3 = (top3 == targets.unsqueeze(-1)).any(dim=-1) & valid_mask

        total_correct += int(correct.sum().item())
        total_top3_correct += int(correct_top3.sum().item())
        total_tokens += n_valid

        clamped = targets.clamp(min=0, max=VOCAB_SIZE - 1)
        combat_mask = valid_mask & combat_lookup[clamped]
        target_mask = valid_mask & target_lookup[clamped]

        combat_tokens += int(combat_mask.sum().item())
        combat_correct += int((correct & combat_mask).sum().item())
        combat_top3_correct += int((correct_top3 & combat_mask).sum().item())

        target_tokens += int(target_mask.sum().item())
        target_correct += int((correct & target_mask).sum().item())
        target_top3_correct += int((correct_top3 & target_mask).sum().item())

        # MoveAngle probe in the LIVE regime: every step evaluated alone (K=1, no state/action
        # history, exactly what injoker-serve runs), with the real facing vs. a random facing.
        move_mask = step_mask & (targets[:, :, 0] == ACTION_MOVE_POSITION)
        if b_idx < facing_probe_batches and bool(move_mask.any()):
            sel = move_mask.reshape(-1)
            k1 = {
                key: val.reshape(-1, 1, *val.shape[2:])[sel]
                for key, val in batch.items()
                if torch.is_tensor(val) and val.dim() >= 2 and val.shape[:2] == step_mask.shape
            }
            k1["step_mask"] = torch.ones((int(sel.sum()), 1), dtype=torch.bool, device=device)
            k1_targets = k1["action_target"]
            k1_mask = k1["step_mask"]
            with autocast_ctx:
                real_logits = model(k1)
            real_errs.append(_angle_bin_errors(real_logits.float(), k1_targets, k1_mask).cpu())
            blind = dict(k1)
            blind["self_cont"] = k1["self_cont"].clone()
            ang = torch.rand(blind["self_cont"].shape[:2], generator=probe_gen) * (2.0 * math.pi)
            ang = ang.to(device=device, dtype=blind["self_cont"].dtype)
            blind["self_cont"][..., SELF_FACING_SLICE.start] = torch.sin(ang)
            blind["self_cont"][..., SELF_FACING_SLICE.start + 1] = torch.cos(ang)
            with autocast_ctx:
                blind_logits = model(blind)
            blind_errs.append(_angle_bin_errors(blind_logits.float(), k1_targets, k1_mask).cpu())

        # Action distribution over FSM-valid pos 0 opening actions + raw non-action rate + Invoke frequency
        open_valid = step_mask & (targets[:, :, 0] != PAD_ID)
        n_open = int(open_valid.sum().item())
        if n_open > 0:
            human_steps += n_open
            h_open = targets[:, :, 0][open_valid].clamp(min=0, max=VOCAB_SIZE - 1)
            m_open_raw = preds[:, :, 0][open_valid].clamp(min=0, max=VOCAB_SIZE - 1)
            raw_non_action_pos0 += int((~pos0_open_mask[m_open_raw]).sum().item())
            m_open_fsm = logits[:, :, 0, :].masked_fill(~pos0_open_mask, float("-inf")).argmax(dim=-1)[
                open_valid
            ]
            human_bucket_counts += torch.bincount(
                bucket_lut[h_open], minlength=len(_BUCKET_NAMES)
            )
            model_bucket_counts += torch.bincount(
                bucket_lut[m_open_fsm], minlength=len(_BUCKET_NAMES)
            )
        human_invoke_count += int(((targets == INVOKE_ID) & valid_mask).sum().item())
        model_invoke_count += int(((preds == INVOKE_ID) & valid_mask).sum().item())

        # Optional qualitative Dota 2 side-by-side frame collection
        need_combat = qualitative_per_group > 0 and len(combat_samples) < qualitative_per_group
        need_target = qualitative_per_group > 0 and len(target_samples) < qualitative_per_group
        if need_combat or need_target:
            bsz, k_len, phrase_len = targets.shape
            batch_cpu = None
            targets_cpu = targets.cpu()
            logits_cpu = None

            # Pick evenly across time steps inside batch rather than clustering adjacent ticks
            step_candidates = []
            for b in range(bsz):
                for t in range(0, k_len, 4):
                    if not bool(step_mask[b, t].item()):
                        continue
                    phr = targets_cpu[b, t].tolist()
                    tid0 = int(phr[0])
                    is_combat = tid0 in CAST_ACTION_TYPE_IDS or INVOKE_ID in phr
                    is_tgt = (
                        any(TARGET_START <= x <= TARGET_END for x in phr)
                        or tid0 == ACTION_ATTACK_TARGET
                    )
                    if (is_combat and need_combat) or (is_tgt and need_target):
                        step_candidates.append((b, t, is_combat, is_tgt, phr))

            if step_candidates:
                batch_cpu = {k: v.cpu() for k, v in batch.items()}
                logits_cpu = logits.cpu()
                for b, t, is_combat, is_tgt, phr in step_candidates:
                    cat: str | None = None
                    if is_combat and len(combat_samples) < qualitative_per_group:
                        cat = "combat_spell"
                    elif is_tgt and len(target_samples) < qualitative_per_group:
                        cat = "target_lasthit"
                    if cat is None:
                        continue

                    sec, team, summary = _summarize_step_state(batch_cpu, b, t)
                    fsm_state = GrammarState.EXPECT_ACTION_OR_WAIT
                    pos0_mask = GrammarFSM.valid_token_mask(fsm_state)
                    pos0_mask[EOS_ID] = False
                    top3_positions: list[tuple[int, list[tuple[str, float]]]] = [
                        (0, _extract_top3(logits_cpu[b, t, 0], pos0_mask))
                    ]
                    try:
                        fsm_state = GrammarFSM.advance(fsm_state, int(phr[0]))
                    except ValueError:
                        fsm_state = GrammarState.EXPECT_ACTION_OR_WAIT
                    for pos in range(1, min(phrase_len, 4)):
                        if phr[pos] in (PAD_ID, EOS_ID):
                            break
                        pos_mask = GrammarFSM.valid_token_mask(fsm_state)
                        top3_positions.append((pos, _extract_top3(logits_cpu[b, t, pos], pos_mask)))
                        try:
                            fsm_state = GrammarFSM.advance(fsm_state, int(phr[pos]))
                        except ValueError:
                            break

                    frame = QualitativeFrame(
                        category=cat,
                        game_time_sec=sec,
                        team=team,
                        state_summary=summary,
                        human_phrase=decode_phrase(phr),
                        top3_by_pos=top3_positions,
                    )
                    if cat == "combat_spell":
                        combat_samples.append(frame)
                    else:
                        target_samples.append(frame)

                    if (
                        len(combat_samples) >= qualitative_per_group
                        and len(target_samples) >= qualitative_per_group
                    ):
                        break

    rtg_sens = (
        measure_rtg_sensitivity(
            model, loader, device=device, amp_dtype=amp_dtype, max_batches=rtg_probe_batches
        )
        if rtg_probe_batches > 0
        else None
    )

    if was_training:
        model.train()

    h_list = [int(x) for x in human_bucket_counts.tolist()]
    m_list = [int(x) for x in model_bucket_counts.tolist()]
    h_denom = max(1, sum(h_list))
    m_denom = max(1, sum(m_list))
    human_pct = {name: h_list[i] / h_denom for i, name in enumerate(_BUCKET_NAMES)}
    model_pct = {name: m_list[i] / m_denom for i, name in enumerate(_BUCKET_NAMES)}
    tv_dist = 0.5 * sum(abs(human_pct[n] - model_pct[n]) for n in _BUCKET_NAMES)
    collapse = (
        (model_pct["wait"] + model_pct["move"] > 0.90 and human_pct["wait"] + human_pct["move"] < 0.85)
        or (human_pct["cast"] >= 0.02 and model_pct["cast"] < 0.20 * human_pct["cast"])
    )

    action_dist = ActionDistribution(
        human_steps=human_steps,
        model_steps=human_steps,
        human_pct=human_pct,
        model_pct=model_pct,
        human_invoke_per_1k=(human_invoke_count * 1000.0 / max(1, human_steps)),
        model_invoke_per_1k=(model_invoke_count * 1000.0 / max(1, human_steps)),
        raw_non_action_pos0_pct=(raw_non_action_pos0 / max(1, human_steps)),
        tv_distance=tv_dist,
        mode_collapse_warning=collapse,
    )

    move_angle = None
    if real_errs:
        re_all, be_all = torch.cat(real_errs), torch.cat(blind_errs)
        move_angle = MoveAngleProbe(
            moves=int(re_all.numel()),
            real_mean_err=float(re_all.mean()),
            real_within1=float((re_all <= 1).float().mean()),
            blind_mean_err=float(be_all.mean()),
            blind_within1=float((be_all <= 1).float().mean()),
            blind_within3=float((be_all <= 3).float().mean()),
        )

    return EvalMetrics(
        val_loss=(loss_sum / valid_batches) if valid_batches > 0 else 0.0,
        overall_token_acc=(total_correct / total_tokens) if total_tokens > 0 else 0.0,
        combat_spell_token_acc=(combat_correct / combat_tokens) if combat_tokens > 0 else 0.0,
        target_token_acc=(target_correct / target_tokens) if target_tokens > 0 else 0.0,
        total_tokens=total_tokens,
        combat_spell_tokens=combat_tokens,
        target_tokens=target_tokens,
        overall_top3_acc=(total_top3_correct / total_tokens) if total_tokens > 0 else 0.0,
        combat_spell_top3_acc=(combat_top3_correct / combat_tokens) if combat_tokens > 0 else 0.0,
        target_top3_acc=(target_top3_correct / target_tokens) if target_tokens > 0 else 0.0,
        action_dist=action_dist,
        move_angle=move_angle,
        rtg_sensitivity=rtg_sens,
        qualitative_samples=[*combat_samples, *target_samples],
    )


def format_eval_report(
    metrics: EvalMetrics,
    header: str = "EVAL",
    include_qualitative: bool = True,
) -> str:
    lines: list[str] = [
        f"[{header}] val_loss={metrics.val_loss:.4f} | "
        f"overall={metrics.overall_token_acc * 100:.2f}% (Top3={metrics.overall_top3_acc * 100:.2f}%, {metrics.total_tokens} tok) | "
        f"combat_spell={metrics.combat_spell_token_acc * 100:.2f}% (Top3={metrics.combat_spell_top3_acc * 100:.2f}%, {metrics.combat_spell_tokens} tok) | "
        f"target={metrics.target_token_acc * 100:.2f}% (Top3={metrics.target_top3_acc * 100:.2f}%, {metrics.target_tokens} tok)"
    ]

    if metrics.action_dist is not None:
        ad = metrics.action_dist
        h_str = " ".join(f"{n}={ad.human_pct[n] * 100:.1f}%" for n in _BUCKET_NAMES)
        m_str = " ".join(f"{n}={ad.model_pct[n] * 100:.1f}%" for n in _BUCKET_NAMES)
        flag = "WARN_MODE_COLLAPSE" if ad.mode_collapse_warning else "OK"
        lines.append(
            f"[{header} DIST] status={flag} TV={ad.tv_distance:.3f} "
            f"raw_eos@pos0={ad.raw_non_action_pos0_pct * 100:.1f}% "
            f"invoke/1k=(human:{ad.human_invoke_per_1k:.1f}, model:{ad.model_invoke_per_1k:.1f}) | "
            f"Human[{h_str}] vs FSM_Model[{m_str}]"
        )

    if metrics.move_angle is not None:
        ma = metrics.move_angle
        # Chance level over 32 bins: mean err 8.0, within+-1 = 3/32 = 9.4%.
        flag = "WARN_FACING_SHORTCUT" if ma.blind_within1 < 0.20 else "OK"
        lines.append(
            f"[{header} MOVE K=1] status={flag} n={ma.moves} | real_facing: err={ma.real_mean_err:.2f}bins "
            f"within1={ma.real_within1 * 100:.1f}% | RANDOM_facing (live-relevant): err={ma.blind_mean_err:.2f}bins "
            f"within1={ma.blind_within1 * 100:.1f}% within3={ma.blind_within3 * 100:.1f}% (chance: 8.00 / 9.4%)"
        )

    if metrics.rtg_sensitivity is not None:
        rs = metrics.rtg_sensitivity
        flag = "WARN_IGNORING_RTG" if rs.low_sensitivity_warning else "OK"
        lines.append(
            f"[{header} RTG ] status={flag} probe=({rs.low_rtg_raw:+.0f}->{rs.high_rtg_raw:+.0f}, n={rs.probe_steps}) "
            f"TV_shift={rs.tv_shift:.4f} KL={rs.kl_shift:.4f} "
            f"aggro_delta={rs.aggro_prob_delta * 100:+.2f}% passive_delta={rs.passive_prob_delta * 100:+.2f}%"
        )

    if include_qualitative and metrics.qualitative_samples:
        lines.append(f"[{header} QUALITATIVE] ({len(metrics.qualitative_samples)} side-by-side frames)")
        for idx, frame in enumerate(metrics.qualitative_samples, start=1):
            preds_desc = " | ".join(
                f"pos{pos}:[" + ", ".join(f"{tok}({p * 100:.1f}%)" for tok, p in top3) + "]"
                for pos, top3 in frame.top3_by_pos
            )
            lines.append(
                f"  #{idx:02d} [{frame.category}] {frame.state_summary}\n"
                f"       Human : {frame.human_phrase}\n"
                f"       Model : {preds_desc}"
            )

    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="Evaluate an Invoker Decision Transformer checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to saved .pt checkpoint")
    parser.add_argument("--data", type=str, required=True, help="Parquet file or shard directory")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-single-match", action="store_true")
    parser.add_argument("--qualitative-samples", type=int, default=10)
    parser.add_argument("--rtg-probe-batches", type=int, default=4)
    parser.add_argument("--no-rtg-probe", action="store_true")
    parser.add_argument("--save-report", type=str, default=None)
    parser.add_argument("--facing-probe-batches", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_cfg"])

    _, val_loader, info = create_dataloaders(
        data_path=args.data,
        context_len=cfg.context_len,
        train_stride=cfg.context_len,
        val_stride=cfg.context_len,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
        allow_single_match=args.allow_single_match,
        pre_order_shift=cfg.pre_order_state,
    )

    model = InvokerDecisionTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    criterion = WeightedActionLoss().to(device)
    probe_batches = 0 if args.no_rtg_probe else args.rtg_probe_batches
    metrics = evaluate_model(
        model,
        val_loader,
        criterion,
        device=device,
        rtg_probe_batches=probe_batches,
        qualitative_per_group=args.qualitative_samples,
        facing_probe_batches=args.facing_probe_batches,
    )

    report = format_eval_report(
        metrics,
        header=f"EVAL matches={info['val_match_ids']} win={info['val_windows']}",
        include_qualitative=True,
    )
    print(report, flush=True)
    if args.save_report:
        out_p = Path(args.save_report)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
