"""Match-grouped Parquet shard loader and context-window PyTorch Dataset (anti-leakage)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset

from injoker_train.features import (
    EncodedTableBatch,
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
) -> dict[int, MatchEpisode]:
    """Reads all Parquet shard(s), validates schema_version=2, and builds sorted MatchEpisodes."""
    files = discover_parquet_files(data_path)
    encoded_shards: list[EncodedTableBatch] = []

    available = set(pq.read_schema(files[0]).names)
    read_cols = [c for c in REQUIRED_PARQUET_COLUMNS if c in available]
    if len(read_cols) != len(REQUIRED_PARQUET_COLUMNS):
        missing = sorted(set(REQUIRED_PARQUET_COLUMNS) - set(read_cols))
        raise ValueError(f"Parquet file {files[0]} is missing required schema v2 columns: {missing}")

    for fp in files:
        table: pa.Table = pq.read_table(fp, columns=read_cols)
        if len(table) == 0:
            continue
        encoded_shards.append(encode_table_features(table, max_phrase_len=max_phrase_len))

    if not encoded_shards:
        raise ValueError(f"Loaded 0 rows across {len(files)} Parquet file(s) at {data_path}")

    # Merge shards and group cleanly by match_id (handles matches spanning shard boundaries too)
    merged: dict[str, np.ndarray] = {}
    merged["match_id"] = np.concatenate([s.match_id for s in encoded_shards], axis=0)
    merged["step_idx"] = np.concatenate([s.step_idx for s in encoded_shards], axis=0)
    for key in _EPISODE_FIELDS:
        merged[key] = np.concatenate([getattr(s, key) for s in encoded_shards], axis=0)

    match_ids = merged["match_id"]
    step_idxs = merged["step_idx"]
    unique_matches = np.unique(match_ids)

    episodes: dict[int, MatchEpisode] = {}
    for mid_val in unique_matches:
        mid = int(mid_val)
        row_mask = match_ids == mid_val
        indices = np.flatnonzero(row_mask)
        order = indices[np.argsort(step_idxs[indices], kind="stable")]
        ep_data = {key: np.ascontiguousarray(merged[key][order]) for key in _EPISODE_FIELDS}
        episodes[mid] = MatchEpisode(match_id=mid, length=len(order), data=ep_data)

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
                sample[key] = torch.from_numpy(padded)
            else:
                sample[key] = torch.from_numpy(np.array(sl, copy=True))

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
) -> tuple[DataLoader, DataLoader, dict[str, object]]:
    """Loads Parquet shards, splits by `match_id`, and creates Train/Val DataLoaders."""
    episodes = load_episodes(data_path, max_phrase_len=max_phrase_len)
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
