"""Schema-validated loaders for Billboard track features and post-hoc artist metadata."""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

__all__ = [
    "ALL_FEATURES",
    "ARTIST_COLUMN",
    "ARTIST_FEATURES",
    "AUDIO_FEATURES",
    "DECADES",
    "DECADE_COLUMN",
    "RECENT_DECADES",
    "REQUIRED_ARTIST_COLUMNS",
    "REQUIRED_TRACK_COLUMNS",
    "TARGET_COLUMN",
    "URI_COLUMN",
    "attach_artist_metadata",
    "load_artist_metadata",
    "load_decade_tracks",
    "load_recent_with_artist_metadata",
]

# Chronological order of the six decade CSV files published in the Kaggle dataset.
DECADES: tuple[str, ...] = ("60s", "70s", "80s", "90s", "00s", "10s")

# Modern streaming-era window used for the primary 2000-2019 experiments.
RECENT_DECADES: tuple[str, ...] = ("00s", "10s")

# Decision-time acoustic and structural features measurable before a track's chart run.
AUDIO_FEATURES: tuple[str, ...] = (
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_ms",
    "time_signature",
    "chorus_hit",
    "sections",
)

# Post-hoc Spotify API artist attributes fetched in November 2025 for leakage diagnostics only.
ARTIST_FEATURES: tuple[str, ...] = ("artist_popularity", "artist_followers")

ALL_FEATURES: tuple[str, ...] = AUDIO_FEATURES + ARTIST_FEATURES

TARGET_COLUMN = "target"
ARTIST_COLUMN = "artist"
DECADE_COLUMN = "decade"
URI_COLUMN = "uri"

REQUIRED_TRACK_COLUMNS: tuple[str, ...] = ("track", ARTIST_COLUMN, URI_COLUMN, *AUDIO_FEATURES, TARGET_COLUMN)
REQUIRED_ARTIST_COLUMNS: tuple[str, ...] = (URI_COLUMN, *ARTIST_FEATURES)

# Spotify artist popularity is bounded to an integer 0..100 index.
MIN_POPULARITY = 0
MAX_POPULARITY = 100


def validate_track_frame(frame: pd.DataFrame, source_name: str) -> None:
    missing = [col for col in REQUIRED_TRACK_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"{source_name} is missing required columns: {missing}")

    if frame[list(REQUIRED_TRACK_COLUMNS)].isna().any().any():
        raise ValueError(f"{source_name} contains null values in required columns")

    target_values = set(frame[TARGET_COLUMN].unique().tolist())
    if not target_values.issubset({0, 1}):
        raise ValueError(f"{source_name} target column must be binary {{0, 1}}, found {sorted(target_values)}")


def load_decade_tracks(data_dir: Path, decades: Sequence[str] = DECADES) -> pd.DataFrame:
    if not decades:
        raise ValueError("decades must contain at least one decade label")

    unknown = [decade for decade in decades if decade not in DECADES]
    if unknown:
        raise ValueError(f"Unsupported decade label(s): {unknown}. Expected subset of {DECADES}")

    frames: list[pd.DataFrame] = []
    for decade in decades:
        csv_path = data_dir / f"dataset-of-{decade}.csv"
        frame = pd.read_csv(csv_path)
        validate_track_frame(frame, csv_path.name)
        frame = frame.copy()
        frame[DECADE_COLUMN] = decade
        frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(int)
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def load_artist_metadata(data_dir: Path) -> pd.DataFrame:
    csv_path = data_dir / "artist_metadata.csv"
    frame = pd.read_csv(csv_path)

    missing = [col for col in REQUIRED_ARTIST_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"{csv_path.name} is missing required columns: {missing}")

    if frame[list(REQUIRED_ARTIST_COLUMNS)].isna().any().any():
        raise ValueError(f"{csv_path.name} contains null values")

    if frame[URI_COLUMN].duplicated().any():
        raise ValueError(f"{csv_path.name} contains duplicate {URI_COLUMN} keys")

    pop = frame["artist_popularity"]
    if bool((pop < MIN_POPULARITY).any() or (pop > MAX_POPULARITY).any()):
        raise ValueError(f"{csv_path.name} artist_popularity values must lie in [{MIN_POPULARITY}, {MAX_POPULARITY}]")

    if bool((frame["artist_followers"] < 0).any()):
        raise ValueError(f"{csv_path.name} artist_followers must be non-negative")

    return frame[list(REQUIRED_ARTIST_COLUMNS)].copy()


def attach_artist_metadata(tracks: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    lookup = metadata.set_index(URI_COLUMN)
    missing_uris = set(tracks[URI_COLUMN]) - set(lookup.index)
    if missing_uris:
        sample = sorted(missing_uris)[:5]
        raise ValueError(f"Tracks are missing artist metadata for {len(missing_uris)} URI(s), e.g. {sample}")

    enriched = tracks.copy()
    aligned = lookup.loc[enriched[URI_COLUMN]]
    for column in ARTIST_FEATURES:
        enriched[column] = aligned[column].to_numpy()
    return enriched


def load_recent_with_artist_metadata(data_dir: Path) -> pd.DataFrame:
    tracks = load_decade_tracks(data_dir, decades=RECENT_DECADES)
    metadata = load_artist_metadata(data_dir)
    return attach_artist_metadata(tracks, metadata)
