"""Offline evaluation metrics: val_loss, overall, combat_spell, and target token accuracies."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import torch
from torch.utils.data import DataLoader

from injoker_train.dataset import create_dataloaders
from injoker_train.loss import WeightedActionLoss
from injoker_train.model import InvokerDecisionTransformer, ModelConfig
from injoker_train.tokens import (
    COMBAT_SPELL_TOKEN_IDS,
    PAD_ID,
    TARGET_TOKEN_IDS,
    VOCAB_SIZE,
)


@dataclass(frozen=True)
class EvalMetrics:
    val_loss: float
    overall_token_acc: float
    combat_spell_token_acc: float
    target_token_acc: float
    total_tokens: int
    combat_spell_tokens: int
    target_tokens: int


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


@torch.no_grad()
def evaluate_model(
    model: InvokerDecisionTransformer,
    loader: DataLoader,
    criterion: WeightedActionLoss,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    max_batches: int | None = None,
) -> EvalMetrics:
    """Evaluates loss and per-group token accuracy without updating gradients."""
    was_training = model.training
    model.eval()

    combat_lookup = _build_group_lookup(COMBAT_SPELL_TOKEN_IDS, device)
    target_lookup = _build_group_lookup(TARGET_TOKEN_IDS, device)

    loss_sum = 0.0
    valid_batches = 0
    total_correct = 0
    total_tokens = 0
    combat_correct = 0
    combat_tokens = 0
    target_correct = 0
    target_tokens = 0

    autocast_ctx = (
        torch.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else nullcontext()
    )

    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        batch = move_batch_to_device(batch, device)
        with autocast_ctx:
            logits = model(batch)
            loss = criterion(logits, batch["action_target"], batch["step_mask"])

        targets = batch["action_target"].masked_fill(~batch["step_mask"].unsqueeze(-1), PAD_ID)
        valid_mask = targets != PAD_ID
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            continue

        loss_sum += float(loss.item())
        valid_batches += 1

        preds = logits.argmax(dim=-1)
        correct = (preds == targets) & valid_mask

        total_correct += int(correct.sum().item())
        total_tokens += n_valid

        clamped = targets.clamp(min=0, max=VOCAB_SIZE - 1)
        combat_mask = valid_mask & combat_lookup[clamped]
        target_mask = valid_mask & target_lookup[clamped]

        combat_tokens += int(combat_mask.sum().item())
        combat_correct += int((correct & combat_mask).sum().item())

        target_tokens += int(target_mask.sum().item())
        target_correct += int((correct & target_mask).sum().item())

    if was_training:
        model.train()

    return EvalMetrics(
        val_loss=(loss_sum / valid_batches) if valid_batches > 0 else 0.0,
        overall_token_acc=(total_correct / total_tokens) if total_tokens > 0 else 0.0,
        combat_spell_token_acc=(combat_correct / combat_tokens) if combat_tokens > 0 else 0.0,
        target_token_acc=(target_correct / target_tokens) if target_tokens > 0 else 0.0,
        total_tokens=total_tokens,
        combat_spell_tokens=combat_tokens,
        target_tokens=target_tokens,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an Invoker Decision Transformer checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to saved .pt checkpoint")
    parser.add_argument("--data", type=str, required=True, help="Parquet file or shard directory")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-single-match", action="store_true")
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
    )

    model = InvokerDecisionTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    criterion = WeightedActionLoss().to(device)
    metrics = evaluate_model(model, val_loader, criterion, device=device)

    print(
        f"[EVAL] matches={info['val_match_ids']} windows={info['val_windows']} | "
        f"val_loss={metrics.val_loss:.4f} "
        f"overall_acc={metrics.overall_token_acc * 100:.2f}% ({metrics.total_tokens} tok) | "
        f"combat_spell_acc={metrics.combat_spell_token_acc * 100:.2f}% ({metrics.combat_spell_tokens} tok) | "
        f"target_acc={metrics.target_token_acc * 100:.2f}% ({metrics.target_tokens} tok)"
    )


if __name__ == "__main__":
    main()
