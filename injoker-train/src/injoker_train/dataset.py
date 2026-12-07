"""Match-grouped Parquet shard loader and context-window PyTorch Dataset (anti-leakage)."""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
import time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset

from injoker_train.pre_order import shift_episode_to_pre_order
from injoker_train.features import (
    MAX_ACTION_PHRASE_LEN,
    REQUIRED_PARQUET_COLUMNS,
    encode_table_features,
)

# All array field names stored per episode (excluding match_id / step_idx keys)
_EPISODE_FIELDS: tuple[str, ...] = (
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
    "self_hp_rate",
    "allies_hp_rate",
    "enemies_hp_rate",
    "ally_creeps_hp_rate",
    "enemy_creeps_hp_rate",
    "ally_structs_hp_rate",
    "enemy_structs_hp_rate",
    "action_in",
    "action_target",
)


@dataclass
class MatchEpisode:
    """Single match trajectory sorted strictly ascending by `step_idx`."""

    match_id: int
    length: int
    data: dict[str, np.ndarray]


def discover_parquet_files(path: str | Path) -> list[Path]:
    """Finds a single `.parquet` file or all `*.parquet` shards under a directory."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Parquet path does not exist: {p}")
    if p.is_file():
        if p.suffix.lower() != ".parquet":
            raise ValueError(f"Expected a .parquet file, got: {p}")
        return [p]
    files = sorted(p.glob("*.parquet"))
    if not files:
        files = sorted(p.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No .parquet shards found under directory: {p}")
    return files


def load_episodes(
    data_path: str | Path,
    max_phrase_len: int = MAX_ACTION_PHRASE_LEN,
    verbose: bool = True,
    pre_order_shift: bool = False,
) -> dict[int, MatchEpisode]:
    """Reads Parquet shard(s) incrementally, validates schema_version=2, and builds MatchEpisodes."""
    files = discover_parquet_files(data_path)

    available = set(pq.read_schema(files[0]).names)
    read_cols = [c for c in REQUIRED_PARQUET_COLUMNS if c in available]
    if len(read_cols) != len(REQUIRED_PARQUET_COLUMNS):
        missing = sorted(set(REQUIRED_PARQUET_COLUMNS) - set(read_cols))
        raise ValueError(f"Parquet file {files[0]} is missing required schema v2 columns: {missing}")

    t0 = time.perf_counter()
    total_rows = 0
    match_chunks: dict[int, list[tuple[np.ndarray, dict[str, np.ndarray]]]] = {}

    for idx, fp in enumerate(files, start=1):
        table: pa.Table = pq.read_table(fp, columns=read_cols, use_threads=False)
        n_rows = len(table)
        if n_rows == 0:
            del table
            continue

        batch = encode_table_features(table, max_phrase_len=max_phrase_len)
        del table

        mids = batch.match_id
        steps = batch.step_idx
        unique_mids = np.unique(mids)
        for mid_val in unique_mids:
            mid = int(mid_val)
            indices = np.flatnonzero(mids == mid_val)
            match_steps = np.ascontiguousarray(steps[indices])
            chunk_data = {
                key: np.ascontiguousarray(getattr(batch, key)[indices])
                for key in _EPISODE_FIELDS
            }
            match_chunks.setdefault(mid, []).append((match_steps, chunk_data))

        total_rows += n_rows
        del batch
        pa.default_memory_pool().release_unused()
        gc.collect()

        if verbose:
            elapsed = time.perf_counter() - t0
            print(
                f"[LOAD] shard {idx}/{len(files)} ({fp.name}) | "
                f"matches={len(match_chunks)} rows={total_rows:,} elapsed={elapsed:.1f}s",
                flush=True,
            )

    if total_rows == 0:
        raise ValueError(f"Loaded 0 rows across {len(files)} Parquet file(s) at {data_path}")

    episodes: dict[int, MatchEpisode] = {}
    shift_stats: dict[str, int] = {}
    for mid in sorted(match_chunks.keys()):
        chunks = match_chunks.pop(mid)
        if len(chunks) == 1:
            ep_steps, ep_data = chunks[0]
            if len(ep_steps) > 1 and np.any(ep_steps[1:] < ep_steps[:-1]):
                order = np.argsort(ep_steps, kind="stable")
                for key in _EPISODE_FIELDS:
                    ep_data[key] = np.ascontiguousarray(ep_data[key][order])
            ep_len = len(ep_steps)
        else:
            all_steps = np.concatenate([c[0] for c in chunks], axis=0)
            needs_sort = len(all_steps) > 1 and np.any(all_steps[1:] < all_steps[:-1])
            order = np.argsort(all_steps, kind="stable") if needs_sort else None
            ep_data = {}
            for key in _EPISODE_FIELDS:
                merged = np.concatenate([c[1].pop(key) for c in chunks], axis=0)
                if order is not None:
                    merged = np.ascontiguousarray(merged[order])
                ep_data[key] = merged
            ep_len = len(all_steps)
        del chunks
        if pre_order_shift and ep_len > 1:
            ep_data = shift_episode_to_pre_order(ep_data, shift_stats)
            ep_len -= 1
        episodes[mid] = MatchEpisode(match_id=mid, length=ep_len, data=ep_data)

    if pre_order_shift and verbose:
        n_t = max(1, shift_stats.get("target_tokens", 0))
        print(
            f"[LOAD] pre-order shift: rows={shift_stats.get('rows', 0):,} | target tokens={n_t:,} "
            f"remapped={shift_stats.get('target_slot_changed', 0) / n_t:.1%} "
            f"unmatched={shift_stats.get('target_unmatched', 0) / n_t:.1%}",
            flush=True,
        )

    gc.collect()
    return episodes


def split_match_ids(
    match_ids: list[int] | np.ndarray,
    val_ratio: float = 0.1,
    seed: int = 42,
    allow_single_match: bool = False,
) -> tuple[list[int], list[int]]:
    """Splits unique `match_id`s into strictly disjoint Train and Validation sets.

    Never splits within a match (row-level random split causes temporal data leakage).
    """
    unique_ids = sorted({int(m) for m in match_ids})
    n = len(unique_ids)
    if n == 0:
        raise ValueError("Cannot split empty match_id collection")
    if n == 1:
        if not allow_single_match:
            raise ValueError(
                "Only 1 match_id found; pass allow_single_match=True (or --smoke-overfit) "
                "for single-match sanity checks, or supply >= 2 matches for match-level split."
            )
        return list(unique_ids), list(unique_ids)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    val_count = max(1, int(round(n * val_ratio)))
    if val_count >= n:
        val_count = n - 1

    val_ids = sorted(unique_ids[int(i)] for i in perm[:val_count])
    train_ids = sorted(unique_ids[int(i)] for i in perm[val_count:])
    return train_ids, val_ids


class InvokerTrajectoryDataset(Dataset):
    """Slices contiguous `context_len` step windows strictly within single matches."""

    def __init__(
        self,
        episodes: dict[int, MatchEpisode],
        match_ids: list[int],
        context_len: int = 32,
        stride: int = 16,
    ) -> None:
        if context_len <= 0 or stride <= 0:
            raise ValueError("context_len and stride must be > 0")
        self.episodes = episodes
        self.match_ids = list(match_ids)
        self.context_len = context_len
        self.stride = stride

        self.windows: list[tuple[int, int, int]] = []  # (match_id, start, end)
        for mid in self.match_ids:
            ep = self.episodes[mid]
            n = ep.length
            if n <= context_len:
                self.windows.append((mid, 0, n))
                continue
            starts = list(range(0, n - context_len + 1, stride))
            last_start = n - context_len
            if starts[-1] != last_start:
                starts.append(last_start)
            for s in starts:
                self.windows.append((mid, s, s + context_len))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        mid, start, end = self.windows[index]
        ep = self.episodes[mid]
        win_len = end - start
        pad_len = self.context_len - win_len

        sample: dict[str, torch.Tensor] = {}
        step_mask = np.zeros(self.context_len, dtype=bool)
        step_mask[pad_len:] = True
        sample["step_mask"] = torch.from_numpy(step_mask)

        for key in _EPISODE_FIELDS:
            sl = ep.data[key][start:end]
            if pad_len > 0:
                padded = np.zeros((self.context_len, *sl.shape[1:]), dtype=sl.dtype)
                padded[pad_len:] = sl
                t = torch.from_numpy(padded)
            else:
                t = torch.from_numpy(np.array(sl, copy=True))
            if t.dtype == torch.float16:
                t = t.to(torch.float32)
            elif t.dtype in (torch.uint8, torch.int16):
                t = t.to(torch.long)
            sample[key] = t

        return sample


def create_dataloaders(
    data_path: str | Path,
    context_len: int = 32,
    train_stride: int = 16,
    val_stride: int = 32,
    batch_size: int = 32,
    val_ratio: float = 0.1,
    seed: int = 42,
    num_workers: int = 0,
    allow_single_match: bool = False,
    max_phrase_len: int = MAX_ACTION_PHRASE_LEN,
    pre_order_shift: bool = False,
) -> tuple[DataLoader, DataLoader, dict[str, object]]:
    """Loads Parquet shards, splits by `match_id`, and creates Train/Val DataLoaders."""
    episodes = load_episodes(data_path, max_phrase_len=max_phrase_len, pre_order_shift=pre_order_shift)
    train_ids, val_ids = split_match_ids(
        list(episodes.keys()),
        val_ratio=val_ratio,
        seed=seed,
        allow_single_match=allow_single_match,
    )

    train_ds = InvokerTrajectoryDataset(
        episodes=episodes,
        match_ids=train_ids,
        context_len=context_len,
        stride=train_stride,
    )
    val_ds = InvokerTrajectoryDataset(
        episodes=episodes,
        match_ids=val_ids,
        context_len=context_len,
        stride=val_stride,
    )

    if num_workers > 0:
        print(
            f"[WARN] num_workers={num_workers} requested, but episodes are already held in RAM; "
            "forking after PyArrow/CUDA can deadlock or duplicate memory. Forcing num_workers=0.",
            flush=True,
        )
        num_workers = 0

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_ds) > batch_size,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    info = {
        "num_matches": len(episodes),
        "train_match_ids": train_ids,
        "val_match_ids": val_ids,
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "total_rows": sum(ep.length for ep in episodes.values()),
    }
    return train_loader, val_loader, info
