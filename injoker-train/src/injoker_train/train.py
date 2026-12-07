"""Training loop with AdamW, cosine LR warmup, automatic AMP, gradient clipping, and checkpoints."""

from __future__ import annotations

import argparse
import dataclasses
from contextlib import nullcontext
import math
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from injoker_train.dataset import create_dataloaders
from injoker_train.eval import evaluate_model, format_eval_report, move_batch_to_device
from injoker_train.loss import WeightedActionLoss
from injoker_train.model import InvokerDecisionTransformer, ModelConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device_and_amp(amp_mode: str) -> tuple[torch.device, torch.dtype | None, bool]:
    """Selects CUDA/CPU device, autocast dtype (`bf16`/`fp16`/None), and GradScaler usage."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if amp_mode == "none":
        return device, None, False
    if device.type == "cuda":
        if amp_mode == "bf16" or (amp_mode == "auto" and torch.cuda.is_bf16_supported()):
            return device, torch.bfloat16, False
        return device, torch.float16, True
    # CPU fallback: float32 for "auto"/"fp16", optional bf16 only if explicitly requested.
    if amp_mode == "bf16":
        return device, torch.bfloat16, False
    return device, None, False


def build_optimizer(model: InvokerDecisionTransformer, lr: float, weight_decay: float) -> AdamW:
    decay_params = []
    no_decay_params = []
    no_decay_modules = (torch.nn.LayerNorm, torch.nn.Embedding)

    decay_names = set()
    for mod_name, mod in model.named_modules():
        for param_name, _ in mod.named_parameters(recurse=False):
            full_name = f"{mod_name}.{param_name}" if mod_name else param_name
            if param_name.endswith("bias") or isinstance(mod, no_decay_modules):
                continue
            decay_names.add(full_name)

    seen = set()
    for full_name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if full_name in decay_names:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    return AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def build_cosine_warmup_scheduler(
    optimizer: AdamW, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.1
) -> LambdaLR:
    total = max(1, total_steps)
    warmup = max(0, min(warmup_steps, total))

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        progress = float(step - warmup) / float(total - warmup)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def save_checkpoint(
    path: Path,
    model: InvokerDecisionTransformer,
    optimizer: AdamW,
    step: int,
    best_val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "best_val_loss": best_val_loss,
            "model_cfg": vars(model.cfg),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        },
        path,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Dota 2 Invoker 5v5 Decision Transformer")
    p.add_argument("--data", type=str, required=True, help="Parquet file or shard directory")
    p.add_argument("--output-dir", type=str, default="checkpoints/injoker_dt")
    p.add_argument("--preset", choices=("small", "base", "large"), default="base")
    p.add_argument("--d-model", type=int, default=None, help="Override d_model of preset")
    p.add_argument("--context-len", type=int, default=32)
    p.add_argument("--train-stride", type=int, default=16)
    p.add_argument("--val-stride", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=None, help="Optional cap on optimizer steps")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--combat-weight", type=float, default=4.0)
    p.add_argument("--invoke-weight", type=float, default=5.0)
    p.add_argument("--attack-target-weight", type=float, default=3.5)
    p.add_argument("--target-weight", type=float, default=4.0)
    p.add_argument(
        "--drop-self-facing",
        action="store_true",
        help="Zero Invoker's own facing input (fixes the 'walk where you face' shortcut of checkpoint5000)",
    )
    p.add_argument(
        "--pre-order-state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pair each action with the state *before* it (row i-1) instead of the post-order "
        "snapshot of the same row. Removes the facing / is_attacking / orb answer leaks. "
        "--no-pre-order-state restores the old pairing.",
    )
    p.add_argument(
        "--hp-rate-features",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Feed per-unit HP-trend (HP ratio change/sec, 0.5s EMA) so a context_len=1 model can "
        "time last hits. --no-hp-rate-features trains the old input set.",
    )
    p.add_argument(
        "--facing-probe-batches",
        type=int,
        default=50,
        help="Val batches used for the facing-blind MoveAngle probe (0 disables)",
    )
    p.add_argument("--amp", choices=("auto", "bf16", "fp16", "none"), default="auto")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--qualitative-samples", type=int, default=10)
    p.add_argument("--rtg-probe-batches", type=int, default=4)
    p.add_argument("--no-rtg-probe", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--smoke-overfit",
        action="store_true",
        help="Allow single-match sanity overfit check cleanly without rejecting 1-match datasets",
    )
    return p.parse_args(argv)


def run_training(args: argparse.Namespace) -> dict[str, float]:
    set_seed(args.seed)
    device, amp_dtype, use_scaler = resolve_device_and_amp(args.amp)
    print(f"[START] Loading dataset from {args.data} ...", flush=True)

    train_loader, val_loader, ds_info = create_dataloaders(
        data_path=args.data,
        context_len=args.context_len,
        train_stride=args.train_stride,
        val_stride=args.val_stride,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
        num_workers=args.num_workers,
        allow_single_match=args.smoke_overfit,
        pre_order_shift=args.pre_order_state,
    )

    cfg = ModelConfig.from_preset(
        args.preset,
        context_len=args.context_len,
        d_model_override=args.d_model,
        drop_self_facing=args.drop_self_facing,
    )
    cfg = dataclasses.replace(
        cfg, pre_order_state=bool(args.pre_order_state), hp_rate_features=bool(args.hp_rate_features)
    )
    model = InvokerDecisionTransformer(cfg).to(device)
    param_count = model.count_parameters()

    criterion = WeightedActionLoss(
        combat_spell_weight=args.combat_weight,
        invoke_weight=args.invoke_weight,
        attack_target_weight=args.attack_target_weight,
        target_weight=args.target_weight,
    ).to(device)

    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(train_loader))
    total_steps = args.max_steps if args.max_steps is not None else args.epochs * steps_per_epoch
    scheduler = build_cosine_warmup_scheduler(
        optimizer, total_steps=total_steps, warmup_steps=min(args.warmup_steps, max(1, total_steps // 5))
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)

    print(
        f"[INIT] device={device} amp={amp_dtype} preset={args.preset} "
        f"ctx={args.context_len} drop_self_facing={cfg.drop_self_facing} pre_order_state={cfg.pre_order_state} hp_rate={cfg.hp_rate_features} "
        f"params={param_count:,} ({param_count / 1e6:.2f}M) | "
        f"matches={ds_info['num_matches']} (train={len(ds_info['train_match_ids'])}, "
        f"val={len(ds_info['val_match_ids'])}) | "
        f"windows=(train={ds_info['train_windows']}, val={ds_info['val_windows']}) | "
        f"rows={ds_info['total_rows']}",
        flush=True,
    )

    out_dir = Path(args.output_dir)
    global_step = 0
    best_val_loss = float("inf")
    initial_loss: float | None = None
    last_loss: float = 0.0
    t0 = time.perf_counter()

    model.train()
    while global_step < total_steps:
        for batch in train_loader:
            if global_step >= total_steps:
                break
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)

            autocast_ctx = (
                torch.autocast(device_type=device.type, dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with autocast_ctx:
                logits = model(batch)
                loss = criterion(logits, batch["action_target"], batch["step_mask"])

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss encountered at step {global_step}: {loss.item()}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_val = float(loss.item())
            if initial_loss is None:
                initial_loss = loss_val
            last_loss = loss_val
            global_step += 1

            if global_step == 1 or global_step % args.log_every == 0 or global_step == total_steps:
                lr_now = scheduler.get_last_lr()[0]
                elapsed = time.perf_counter() - t0
                print(
                    f"[STEP {global_step:05d}/{total_steps:05d}] "
                    f"loss={loss_val:.4f} grad_norm={grad_norm:.3f} lr={lr_now:.2e} elapsed={elapsed:.1f}s",
                    flush=True,
                )

            if global_step % args.eval_every == 0:
                probe_batches = 0 if args.no_rtg_probe else args.rtg_probe_batches
                val_metrics = evaluate_model(
                    model,
                    val_loader,
                    criterion,
                    device=device,
                    amp_dtype=amp_dtype,
                    rtg_probe_batches=probe_batches,
                    qualitative_per_group=0,
                    facing_probe_batches=args.facing_probe_batches,
                )
                print(
                    format_eval_report(
                        val_metrics,
                        header=f"VAL  {global_step:05d}",
                        include_qualitative=False,
                    ),
                    flush=True,
                )
                if val_metrics.val_loss < best_val_loss:
                    best_val_loss = val_metrics.val_loss
                    save_checkpoint(out_dir / "best.pt", model, optimizer, global_step, best_val_loss)

            if global_step % args.save_every == 0:
                save_checkpoint(
                    out_dir / f"checkpoint_step_{global_step:05d}.pt",
                    model,
                    optimizer,
                    global_step,
                    best_val_loss,
                )

    probe_batches = 0 if args.no_rtg_probe else args.rtg_probe_batches
    final_eval = evaluate_model(
        model,
        val_loader,
        criterion,
        device=device,
        amp_dtype=amp_dtype,
        rtg_probe_batches=probe_batches,
        qualitative_per_group=args.qualitative_samples,
        facing_probe_batches=args.facing_probe_batches,
    )
    final_report = format_eval_report(
        final_eval, header="FINAL EVAL", include_qualitative=True
    )
    print(final_report, flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_report.txt").write_text(final_report + "\n", encoding="utf-8")
    save_checkpoint(out_dir / "last.pt", model, optimizer, global_step, final_eval.val_loss)

    return {
        "params": float(param_count),
        "initial_loss": initial_loss if initial_loss is not None else 0.0,
        "final_train_loss": last_loss,
        "final_val_loss": final_eval.val_loss,
        "overall_token_acc": final_eval.overall_token_acc,
        "overall_top3_acc": final_eval.overall_top3_acc,
        "combat_spell_token_acc": final_eval.combat_spell_token_acc,
        "combat_spell_top3_acc": final_eval.combat_spell_top3_acc,
        "target_token_acc": final_eval.target_token_acc,
        "target_top3_acc": final_eval.target_top3_acc,
    }


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args(argv)
    run_training(args)


if __name__ == "__main__":
    main()
