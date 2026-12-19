"""Tests for decision-time audio benchmarks and post-hoc artist leakage diagnostics."""

import numpy as np
import pandas as pd

from spotify_hit_prediction.data import ARTIST_FEATURES, AUDIO_FEATURES, DECADES
from spotify_hit_prediction.experiments import (
    run_decision_time_baselines,
    run_forward_chaining,
    run_instrumentalness_audit,
    run_leakage_diagnostic,
)


def make_synthetic_tracks(rows_per_decade: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    artists = [f"Artist_{i}" for i in range(20)]

    for decade_idx, decade in enumerate(DECADES):
        for row_idx in range(rows_per_decade):
            artist_idx = (row_idx + decade_idx * 3) % len(artists)
            artist = artists[artist_idx]
            target = 1 if artist_idx % 2 == 0 else 0
            # Give instrumentalness a clear negative link to hits, mirroring the real dataset.
            instrumentalness = float(rng.uniform(0.0, 0.005)) if target == 1 else float(rng.uniform(0.05, 0.7))
            record: dict[str, object] = {
                "track": f"{decade}_track_{row_idx}",
                "artist": artist,
                "uri": f"spotify:track:{decade}_{row_idx}",
                "decade": decade,
                "target": target,
            }
            for feat in AUDIO_FEATURES:
                if feat == "instrumentalness":
                    record[feat] = instrumentalness
                elif feat == "acousticness":
                    record[feat] = max(0.0, 0.7 - 0.1 * decade_idx + float(rng.normal(0.0, 0.05)))
                elif feat == "loudness":
                    record[feat] = -12.0 + 0.8 * decade_idx + float(rng.normal(0.0, 1.0))
                else:
                    record[feat] = float(rng.normal(0.5 + 0.3 * target, 0.2))
            # Post-hoc artist metadata directly correlates with artist identity and target.
            record["artist_popularity"] = int(np.clip(75 if target == 1 else 25 + artist_idx, 0, 100))
            record["artist_followers"] = int((500_000 if target == 1 else 5_000) + artist_idx * 1_000)
            records.append(record)

    return pd.DataFrame(records)


def test_run_decision_time_baselines_returns_paired_comparisons_and_drift() -> None:
    df = make_synthetic_tracks(rows_per_decade=50, seed=1)
    recent = df[df["decade"].isin(["00s", "10s"])].reset_index(drop=True)

    result = run_decision_time_baselines(df, recent, seeds=(0, 1, 2), n_estimators=20, n_jobs=1)

    assert set(result["models"].keys()) == {
        "logistic_2000_2019",
        "rf_all_decades",
        "rf_2000_2019",
        "hgb_2000_2019",
    }
    assert result["models"]["rf_2000_2019"]["mean"] > 0.7
    assert "era_segmentation_gain" in result["paired"]
    assert "hgb_vs_rf" in result["paired"]
    assert len(result["decade_drift"]) == len(DECADES)


def test_run_forward_chaining_covers_all_five_transitions() -> None:
    df = make_synthetic_tracks(rows_per_decade=40, seed=2)

    transitions = run_forward_chaining(df, seeds=(0, 1), n_estimators=20, n_jobs=1)

    labels = [entry["transition"] for entry in transitions]
    assert labels == ["60s->70s", "70s->80s", "80s->90s", "90s->00s", "00s->10s"]
    for entry in transitions:
        assert 0.0 <= entry["in_decade"]["mean"] <= 1.0
        assert 0.0 <= entry["next_decade"]["mean"] <= 1.0


def test_run_instrumentalness_audit_includes_noise_control_and_slices() -> None:
    df = make_synthetic_tracks(rows_per_decade=60, seed=3)
    recent = df[df["decade"].isin(["00s", "10s"])].reset_index(drop=True)

    audit = run_instrumentalness_audit(recent, seeds=(0, 1), n_estimators=20, n_repeats=2, n_jobs=1)

    feature_names = [row["feature"] for row in audit["permutation_importance"]]
    assert "instrumentalness" in feature_names
    assert "random_noise" in feature_names
    assert audit["permutation_importance"][0]["feature"] == "instrumentalness"
    assert set(audit["slices"].keys()) == {"vocal_under_0_01", "instrumental_0_01_plus"}


def test_run_leakage_diagnostic_captures_split_and_temporal_metrics() -> None:
    df = make_synthetic_tracks(rows_per_decade=60, seed=4)
    recent = df[df["decade"].isin(["00s", "10s"])].reset_index(drop=True)
    assert all(col in recent.columns for col in ARTIST_FEATURES)

    diag = run_leakage_diagnostic(recent, seeds=(0, 1, 2), n_estimators=20, n_jobs=1)

    assert set(diag["random_vs_by_artist"].keys()) == {"random", "by_artist"}
    for split_name in ("random", "by_artist"):
        assert set(diag["random_vs_by_artist"][split_name].keys()) == {"audio", "artist_only", "all_seventeen"}
    assert "repeat_artists" in diag["temporal_00s_to_10s"]
    assert len(diag["temporal_00s_to_10s"]["popularity_false_positives"]) == 4
    assert len(diag["temporal_00s_to_10s"]["cutoff_sweep"]) == 3
    assert -1.0 <= diag["spearman_popularity_followers"] <= 1.0
