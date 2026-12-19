"""Deterministic random, grouped-by-artist, and forward-chaining splitters."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from spotify_hit_prediction.data import ARTIST_COLUMN, DECADE_COLUMN, DECADES, TARGET_COLUMN

__all__ = [
    "SplitIndices",
    "forward_decade_split",
    "grouped_artist_split",
    "repeat_artist_mask",
    "stratified_random_split",
]

DECADE_ORDER: dict[str, int] = {decade: idx for idx, decade in enumerate(DECADES)}


@dataclass(frozen=True)
class SplitIndices:
    train: NDArray[np.intp]
    test: NDArray[np.intp]


def stratified_random_split(df: pd.DataFrame, *, test_size: float, seed: int) -> SplitIndices:
    positions = np.arange(len(df), dtype=np.intp)
    train_idx, test_idx = train_test_split(
        positions,
        test_size=test_size,
        stratify=df[TARGET_COLUMN].to_numpy(),
        random_state=seed,
    )
    return SplitIndices(train=np.asarray(train_idx, dtype=np.intp), test=np.asarray(test_idx, dtype=np.intp))


def grouped_artist_split(df: pd.DataFrame, *, test_size: float, seed: int) -> SplitIndices:
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, df[TARGET_COLUMN], groups=df[ARTIST_COLUMN]))

    train_artists = set(df.iloc[train_idx][ARTIST_COLUMN])
    test_artists = set(df.iloc[test_idx][ARTIST_COLUMN])
    overlap = train_artists & test_artists
    if overlap:
        raise AssertionError(f"Grouped split leaked {len(overlap)} artist(s) across train and test")

    return SplitIndices(train=np.asarray(train_idx, dtype=np.intp), test=np.asarray(test_idx, dtype=np.intp))


def forward_decade_split(
    df: pd.DataFrame,
    *,
    train_decades: Sequence[str],
    test_decade: str,
) -> SplitIndices:
    if not train_decades:
        raise ValueError("train_decades must not be empty")
    if test_decade not in DECADE_ORDER:
        raise ValueError(f"Unknown test_decade: {test_decade}")
    for decade in train_decades:
        if decade not in DECADE_ORDER:
            raise ValueError(f"Unknown train decade: {decade}")

    test_rank = DECADE_ORDER[test_decade]
    max_train_rank = max(DECADE_ORDER[decade] for decade in train_decades)
    if max_train_rank >= test_rank:
        raise ValueError(
            f"All train_decades ({list(train_decades)}) must strictly precede test_decade ({test_decade})"
        )

    decade_series = df[DECADE_COLUMN]
    train_idx = np.flatnonzero(decade_series.isin(train_decades).to_numpy()).astype(np.intp)
    test_idx = np.flatnonzero((decade_series == test_decade).to_numpy()).astype(np.intp)
    return SplitIndices(train=train_idx, test=test_idx)


def repeat_artist_mask(train_df: pd.DataFrame, test_df: pd.DataFrame) -> NDArray[np.bool_]:
    seen_artists = set(train_df[ARTIST_COLUMN])
    return np.asarray(test_df[ARTIST_COLUMN].isin(seen_artists).to_numpy(), dtype=np.bool_)
