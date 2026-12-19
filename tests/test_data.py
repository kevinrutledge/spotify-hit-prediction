"""Tests for schema-validated track and artist metadata loaders."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from spotify_hit_prediction.data import (
    ARTIST_FEATURES,
    AUDIO_FEATURES,
    DECADES,
    RECENT_DECADES,
    attach_artist_metadata,
    load_artist_metadata,
    load_decade_tracks,
    load_recent_with_artist_metadata,
)

REPO_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def write_track_csv(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def make_track_row(idx: int, *, artist: str = "Artist A", target: int = 1) -> dict[str, object]:
    row: dict[str, object] = {
        "track": f"Track {idx}",
        "artist": artist,
        "uri": f"spotify:track:{idx}",
        "target": target,
    }
    for offset, feature in enumerate(AUDIO_FEATURES):
        row[feature] = float(idx + offset) * 0.1
    return row


def test_load_decade_tracks_validates_and_tags_decades(tmp_path: Path) -> None:
    write_track_csv(tmp_path / "dataset-of-00s.csv", [make_track_row(1, target=1), make_track_row(2, target=0)])
    write_track_csv(tmp_path / "dataset-of-10s.csv", [make_track_row(3, target=1)])

    df = load_decade_tracks(tmp_path, decades=RECENT_DECADES)

    assert len(df) == 3
    assert list(df["decade"]) == ["00s", "00s", "10s"]
    assert set(df["target"]) == {0, 1}


def test_load_decade_tracks_rejects_unknown_decade(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported decade"):
        load_decade_tracks(tmp_path, decades=("20s",))


def test_load_decade_tracks_rejects_missing_columns(tmp_path: Path) -> None:
    pd.DataFrame([{"track": "Bad", "artist": "X", "uri": "spotify:track:1", "target": 1}]).to_csv(
        tmp_path / "dataset-of-00s.csv", index=False
    )

    with pytest.raises(ValueError, match="missing required columns"):
        load_decade_tracks(tmp_path, decades=("00s",))


def test_load_decade_tracks_rejects_non_binary_target(tmp_path: Path) -> None:
    write_track_csv(tmp_path / "dataset-of-00s.csv", [make_track_row(1, target=2)])

    with pytest.raises(ValueError, match="binary"):
        load_decade_tracks(tmp_path, decades=("00s",))


def test_load_artist_metadata_validates_bounds_and_uniqueness(tmp_path: Path) -> None:
    pd.DataFrame(
        [
            {"uri": "spotify:track:1", "artist_popularity": 72, "artist_followers": 500000},
            {"uri": "spotify:track:2", "artist_popularity": 10, "artist_followers": 0},
        ]
    ).to_csv(tmp_path / "artist_metadata.csv", index=False)

    meta = load_artist_metadata(tmp_path)
    assert list(meta.columns) == ["uri", *ARTIST_FEATURES]
    assert len(meta) == 2

    pd.DataFrame(
        [
            {"uri": "spotify:track:1", "artist_popularity": 105, "artist_followers": 10},
        ]
    ).to_csv(tmp_path / "artist_metadata.csv", index=False)
    with pytest.raises(ValueError, match="artist_popularity"):
        load_artist_metadata(tmp_path)

    pd.DataFrame(
        [
            {"uri": "spotify:track:1", "artist_popularity": 50, "artist_followers": 10},
            {"uri": "spotify:track:1", "artist_popularity": 50, "artist_followers": 10},
        ]
    ).to_csv(tmp_path / "artist_metadata.csv", index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_artist_metadata(tmp_path)


def test_attach_artist_metadata_preserves_order_and_fails_on_missing_uri(tmp_path: Path) -> None:
    write_track_csv(tmp_path / "dataset-of-00s.csv", [make_track_row(2), make_track_row(1)])
    pd.DataFrame(
        [
            {"uri": "spotify:track:1", "artist_popularity": 80, "artist_followers": 1000},
            {"uri": "spotify:track:2", "artist_popularity": 20, "artist_followers": 50},
        ]
    ).to_csv(tmp_path / "artist_metadata.csv", index=False)

    tracks = load_decade_tracks(tmp_path, decades=("00s",))
    meta = load_artist_metadata(tmp_path)
    joined = attach_artist_metadata(tracks, meta)

    assert list(joined["uri"]) == ["spotify:track:2", "spotify:track:1"]
    assert list(joined["artist_popularity"]) == [20, 80]

    missing_meta = meta.iloc[:1].copy()
    with pytest.raises(ValueError, match="missing artist metadata"):
        attach_artist_metadata(tracks, missing_meta)


def test_committed_metadata_and_manifest_schema() -> None:
    manifest = json.loads((REPO_DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_tracks"] == 41106
    assert manifest["total_hits"] == 20553
    assert len(manifest["files"]) == len(DECADES)

    meta = load_artist_metadata(REPO_DATA_DIR)
    assert len(meta) == 12135
    assert int(meta["artist_popularity"].isna().sum()) == 0
    assert int(meta["artist_followers"].isna().sum()) == 0

    if all((REPO_DATA_DIR / f"dataset-of-{decade}.csv").is_file() for decade in DECADES):
        for entry in manifest["files"]:
            path = REPO_DATA_DIR / entry["filename"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]

        all_tracks = load_decade_tracks(REPO_DATA_DIR, decades=DECADES)
        assert len(all_tracks) == 41106
        assert int(all_tracks["target"].sum()) == 20553

        recent = load_recent_with_artist_metadata(REPO_DATA_DIR)
        assert len(recent) == 12270
        assert recent["artist"].nunique() == 5873
