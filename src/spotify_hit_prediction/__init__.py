"""Decision-time audio modeling and post-hoc artist leakage diagnostics."""

from spotify_hit_prediction.data import (
    ALL_FEATURES,
    ARTIST_FEATURES,
    AUDIO_FEATURES,
    DECADES,
    RECENT_DECADES,
    load_artist_metadata,
    load_decade_tracks,
    load_recent_with_artist_metadata,
)
from spotify_hit_prediction.evaluation import (
    ClassificationRates,
    IntervalSummary,
    McNemarResult,
    PairedComparison,
    classification_rates,
    exact_mcnemar,
    paired_difference_summary,
    summarize_runs,
)
from spotify_hit_prediction.experiments import run_all_experiments
from spotify_hit_prediction.splits import (
    SplitIndices,
    forward_decade_split,
    grouped_artist_split,
    stratified_random_split,
)

__all__ = [
    "ALL_FEATURES",
    "ARTIST_FEATURES",
    "AUDIO_FEATURES",
    "ClassificationRates",
    "DECADES",
    "IntervalSummary",
    "McNemarResult",
    "PairedComparison",
    "RECENT_DECADES",
    "SplitIndices",
    "classification_rates",
    "exact_mcnemar",
    "forward_decade_split",
    "grouped_artist_split",
    "load_artist_metadata",
    "load_decade_tracks",
    "load_recent_with_artist_metadata",
    "paired_difference_summary",
    "run_all_experiments",
    "stratified_random_split",
    "summarize_runs",
]
