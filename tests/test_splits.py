"""Tests for deterministic random, grouped-by-artist, and forward-chaining splits."""

import numpy as np
import pandas as pd
import pytest

from spotify_hit_prediction.splits import (
    forward_decade_split,
    grouped_artist_split,
    repeat_artist_mask,
    stratified_random_split,
)


def make_panel() -> pd.DataFrame:
    rows = []
    for i in range(40):
        decade = "00s" if i < 20 else "10s"
        artist = f"Artist_{i % 10}"
        target = i % 2
        rows.append({"track": f"T{i}", "artist": artist, "decade": decade, "target": target})
    return pd.DataFrame(rows)


def test_stratified_random_split_is_reproducible_and_disjoint() -> None:
    df = make_panel()
    first = stratified_random_split(df, test_size=0.25, seed=7)
    second = stratified_random_split(df, test_size=0.25, seed=7)

    assert np.array_equal(first.train, second.train)
    assert np.array_equal(first.test, second.test)
    assert len(set(first.train.tolist()) & set(first.test.tolist())) == 0
    assert len(first.train) + len(first.test) == len(df)
    assert df.iloc[first.test]["target"].mean() == pytest.approx(0.5)


def test_grouped_artist_split_has_zero_artist_overlap() -> None:
    df = make_panel()
    split = grouped_artist_split(df, test_size=0.2, seed=42)

    train_artists = set(df.iloc[split.train]["artist"])
    test_artists = set(df.iloc[split.test]["artist"])
    assert len(train_artists & test_artists) == 0
    assert len(split.train) + len(split.test) == len(df)


def test_forward_decade_split_enforces_strict_chronological_order() -> None:
    df = make_panel()
    split = forward_decade_split(df, train_decades=("00s",), test_decade="10s")

    assert set(df.iloc[split.train]["decade"]) == {"00s"}
    assert set(df.iloc[split.test]["decade"]) == {"10s"}

    with pytest.raises(ValueError, match="strictly precede"):
        forward_decade_split(df, train_decades=("10s",), test_decade="00s")

    with pytest.raises(ValueError, match="strictly precede"):
        forward_decade_split(df, train_decades=("00s", "10s"), test_decade="10s")


def test_repeat_artist_mask_identifies_seen_artists_only() -> None:
    train_df = pd.DataFrame({"artist": ["A", "B", "A"]})
    test_df = pd.DataFrame({"artist": ["B", "C", "A", "D"]})

    mask = repeat_artist_mask(train_df, test_df)
    assert mask.tolist() == [True, False, True, False]
