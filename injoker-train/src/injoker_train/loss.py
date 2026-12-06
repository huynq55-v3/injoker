"""Weighted Cross-Entropy loss compensating for Wait/Move class imbalance in Dota 2 replays."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from injoker_train.tokens import (
    ACTION_ATTACK_TARGET,
    ACTION_MOVE_GLOBAL,
    ACTION_PICKUP_RUNE,
    COMBAT_SPELL_TOKEN_IDS,
    DELAY_TOKEN_IDS,
    INVOKE_ID,
    MINIMAP_TOKEN_IDS,
    MOVE_TOKEN_IDS,
    PAD_ID,
    TARGET_TOKEN_IDS,
    VOCAB_SIZE,
)


def build_token_loss_weights(
    vocab_size: int = VOCAB_SIZE,
    combat_spell_weight: float = 4.0,
    invoke_weight: float = 5.0,
    attack_target_weight: float = 3.5,
    target_weight: float = 4.0,
    minimap_weight: float = 2.0,
    delay_move_weight: float = 1.0,
) -> torch.Tensor:
    """Builds per-token Cross-Entropy weights boosting rare spell/combo/target tokens 3.5x-5x."""
    weights = torch.ones(vocab_size, dtype=torch.float32)
    for tok_id in (*DELAY_TOKEN_IDS, *MOVE_TOKEN_IDS):
        weights[tok_id] = delay_move_weight
    for tok_id in MINIMAP_TOKEN_IDS:
        weights[tok_id] = minimap_weight
    weights[ACTION_MOVE_GLOBAL] = minimap_weight
    weights[ACTION_ATTACK_TARGET] = attack_target_weight
    weights[ACTION_PICKUP_RUNE] = attack_target_weight
    for tok_id in COMBAT_SPELL_TOKEN_IDS:
        weights[tok_id] = combat_spell_weight
    weights[INVOKE_ID] = invoke_weight
    for tok_id in TARGET_TOKEN_IDS:
        weights[tok_id] = target_weight
    weights[PAD_ID] = 0.0
    return weights


class WeightedActionLoss(nn.Module):
    """Autoregressive action Cross-Entropy loss ignoring PAD tokens and padded context steps."""

    def __init__(
        self,
        combat_spell_weight: float = 4.0,
        invoke_weight: float = 5.0,
        attack_target_weight: float = 3.5,
        target_weight: float = 4.0,
        minimap_weight: float = 2.0,
        delay_move_weight: float = 1.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        weights = build_token_loss_weights(
            vocab_size=VOCAB_SIZE,
            combat_spell_weight=combat_spell_weight,
            invoke_weight=invoke_weight,
            attack_target_weight=attack_target_weight,
            target_weight=target_weight,
            minimap_weight=minimap_weight,
            delay_move_weight=delay_move_weight,
        )
        self.register_buffer("class_weights", weights)
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        step_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Computes scalar weighted CE loss over `[B, K, L, VOCAB_SIZE]` logits."""
        if step_mask is not None:
            targets = targets.masked_fill(~step_mask.unsqueeze(-1), PAD_ID)

        flat_logits = logits.reshape(-1, logits.shape[-1])
        flat_targets = targets.reshape(-1)
        return F.cross_entropy(
            flat_logits,
            flat_targets,
            weight=self.class_weights,
            ignore_index=PAD_ID,
            label_smoothing=self.label_smoothing,
        )
