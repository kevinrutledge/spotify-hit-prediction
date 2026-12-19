"""Reproducible decision-time audio benchmarks and post-hoc artist leakage diagnostics."""

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from numpy.typing import NDArray
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from spotify_hit_prediction.data import (
    ALL_FEATURES,
    ARTIST_COLUMN,
    ARTIST_FEATURES,
    AUDIO_FEATURES,
    DECADE_COLUMN,
    DECADES,
    RECENT_DECADES,
    TARGET_COLUMN,
    load_decade_tracks,
    load_recent_with_artist_metadata,
)
from spotify_hit_prediction.evaluation import (
    IntervalSummary,
    PairedComparison,
    classification_rates,
    exact_mcnemar,
    paired_difference_summary,
    summarize_runs,
    threshold_predictions,
)
from spotify_hit_prediction.splits import (
    forward_decade_split,
    grouped_artist_split,
    repeat_artist_mask,
    stratified_random_split,
)

__all__ = [
    "DEFAULT_SEEDS",
    "DEFAULT_TEST_SIZE",
    "FOREST_MAX_DEPTH",
    "FOREST_N_ESTIMATORS",
    "INSTRUMENTALNESS_THRESHOLD",
    "POPULARITY_BANDS",
    "REFERENCE_SEED",
    "make_hist_gradient_boosting",
    "make_logistic_baseline",
    "make_random_forest",
    "run_all_experiments",
    "run_decision_time_baselines",
    "run_forward_chaining",
    "run_instrumentalness_audit",
    "run_leakage_diagnostic",
]

# Ten fixed seeds used across multi-seed stability and paired Nadeau-Bengio intervals.
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(10))

# Standard 80/20 holdout ratio matching the original evaluation protocol.
DEFAULT_TEST_SIZE = 0.2

# Fixed reference seed for per-track paired diagnostics (McNemar, confusion slices, cutoff sweep).
REFERENCE_SEED = 42

# Hand-set forest configuration used consistently across all decision-time and leakage checks.
FOREST_N_ESTIMATORS = 200
FOREST_MAX_DEPTH = 25

# Threshold separating vocal-led commercial tracks (< 0.01) from instrumental-heavy tracks (>= 0.01).
INSTRUMENTALNESS_THRESHOLD = 0.01

# Half-open [low, high) artist_popularity bins for auditing post-hoc false-positive concentration.
POPULARITY_BANDS: tuple[tuple[int, int], ...] = ((0, 40), (40, 60), (60, 80), (80, 101))

# Decision thresholds evaluated in the temporal cutoff calibration sweep.
CUTOFF_THRESHOLDS: tuple[float, ...] = (0.5, 0.6, 0.7)

# Logistic regression solver budget for standardized 15-feature audio inputs.
LOGISTIC_MAX_ITER = 1000

# Histogram gradient-boosted trees configuration (portable LightGBM-style GBDT in scikit-learn).
HGB_LEARNING_RATE = 0.05
HGB_MAX_DEPTH = 6
HGB_L2_REGULARIZATION = 0.1


def make_random_forest(
    seed: int,
    *,
    n_estimators: int = FOREST_N_ESTIMATORS,
    max_depth: int | None = FOREST_MAX_DEPTH,
    n_jobs: int = -1,
) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
        n_jobs=n_jobs,
    )


def make_logistic_baseline(seed: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=LOGISTIC_MAX_ITER, random_state=seed)),
        ]
    )


def make_hist_gradient_boosting(
    seed: int,
    *,
    max_iter: int = FOREST_N_ESTIMATORS,
) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=max_iter,
        max_depth=HGB_MAX_DEPTH,
        learning_rate=HGB_LEARNING_RATE,
        l2_regularization=HGB_L2_REGULARIZATION,
        random_state=seed,
    )


def summary_dict(summary: IntervalSummary) -> dict[str, Any]:
    return asdict(summary)


def paired_dict(comparison: PairedComparison) -> dict[str, Any]:
    return asdict(comparison)


def run_decision_time_baselines(
    all_tracks: pd.DataFrame,
    recent_tracks: pd.DataFrame,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    n_estimators: int = FOREST_N_ESTIMATORS,
    n_jobs: int = -1,
) -> dict[str, Any]:
    audio_cols = list(AUDIO_FEATURES)
    all_frame = all_tracks.reset_index(drop=True)
    recent_positions = np.flatnonzero(all_frame[DECADE_COLUMN].isin(RECENT_DECADES).to_numpy())
    if len(recent_positions) != len(recent_tracks):
        raise ValueError("recent_tracks row count must match the 2000-2019 subset of all_tracks")

    recent_view = all_frame.iloc[recent_positions].reset_index(drop=True)
    earlier_positions = np.flatnonzero(~all_frame[DECADE_COLUMN].isin(RECENT_DECADES).to_numpy())

    scores: dict[str, list[float]] = {
        "logistic_2000_2019": [],
        "rf_all_decades": [],
        "rf_2000_2019": [],
        "hgb_2000_2019": [],
    }

    for seed in seeds:
        split = stratified_random_split(recent_view, test_size=DEFAULT_TEST_SIZE, seed=seed)
        x_train_recent = recent_view.iloc[split.train][audio_cols]
        y_train_recent = recent_view.iloc[split.train][TARGET_COLUMN].to_numpy(dtype=np.int64)
        x_test = recent_view.iloc[split.test][audio_cols]
        y_test = recent_view.iloc[split.test][TARGET_COLUMN].to_numpy(dtype=np.int64)

        # Exclude the exact 2000-2019 test positions from the pooled 1960-2019 training matrix.
        pooled_train_positions = np.concatenate([earlier_positions, recent_positions[split.train]])
        x_train_all = all_frame.iloc[pooled_train_positions][audio_cols]
        y_train_all = all_frame.iloc[pooled_train_positions][TARGET_COLUMN].to_numpy(dtype=np.int64)

        logistic = make_logistic_baseline(seed).fit(x_train_recent, y_train_recent)
        rf_all = make_random_forest(seed, n_estimators=n_estimators, n_jobs=n_jobs).fit(x_train_all, y_train_all)
        rf_recent = make_random_forest(seed, n_estimators=n_estimators, n_jobs=n_jobs).fit(
            x_train_recent, y_train_recent
        )
        hgb_recent = make_hist_gradient_boosting(seed, max_iter=n_estimators).fit(
            x_train_recent, y_train_recent
        )

        scores["logistic_2000_2019"].append(float((logistic.predict(x_test) == y_test).mean()))
        scores["rf_all_decades"].append(float((rf_all.predict(x_test) == y_test).mean()))
        scores["rf_2000_2019"].append(float((rf_recent.predict(x_test) == y_test).mean()))
        scores["hgb_2000_2019"].append(float((hgb_recent.predict(x_test) == y_test).mean()))

    decade_drift: list[dict[str, Any]] = []
    for decade in DECADES:
        part = all_frame[all_frame[DECADE_COLUMN] == decade]
        decade_drift.append(
            {
                "decade": decade,
                "tracks": len(part),
                "hit_rate": float(part[TARGET_COLUMN].mean()),
                "acousticness_mean": float(part["acousticness"].mean()),
                "loudness_mean": float(part["loudness"].mean()),
                "energy_mean": float(part["energy"].mean()),
                "danceability_mean": float(part["danceability"].mean()),
                "instrumentalness_mean": float(part["instrumentalness"].mean()),
            }
        )

    return {
        "majority_baseline": 0.5,
        "models": {name: summary_dict(summarize_runs(vals)) for name, vals in scores.items()},
        "paired": {
            "era_segmentation_gain": paired_dict(
                paired_difference_summary(
                    scores["rf_2000_2019"],
                    scores["rf_all_decades"],
                    test_fraction=DEFAULT_TEST_SIZE,
                )
            ),
            "hgb_vs_rf": paired_dict(
                paired_difference_summary(
                    scores["hgb_2000_2019"],
                    scores["rf_2000_2019"],
                    test_fraction=DEFAULT_TEST_SIZE,
                )
            ),
            "rf_vs_logistic": paired_dict(
                paired_difference_summary(
                    scores["rf_2000_2019"],
                    scores["logistic_2000_2019"],
                    test_fraction=DEFAULT_TEST_SIZE,
                )
            ),
        },
        "decade_drift": decade_drift,
    }


def run_forward_chaining(
    all_tracks: pd.DataFrame,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    n_estimators: int = FOREST_N_ESTIMATORS,
    n_jobs: int = -1,
) -> list[dict[str, Any]]:
    audio_cols = list(AUDIO_FEATURES)
    transitions: list[dict[str, Any]] = []

    for idx in range(len(DECADES) - 1):
        train_decade = DECADES[idx]
        test_decade = DECADES[idx + 1]
        chrono = forward_decade_split(all_tracks, train_decades=(train_decade,), test_decade=test_decade)
        past = all_tracks.iloc[chrono.train].reset_index(drop=True)
        future = all_tracks.iloc[chrono.test].reset_index(drop=True)

        x_future = future[audio_cols]
        y_future = future[TARGET_COLUMN].to_numpy(dtype=np.int64)

        in_scores: list[float] = []
        next_scores: list[float] = []
        drops: list[float] = []

        for seed in seeds:
            holdout = stratified_random_split(past, test_size=DEFAULT_TEST_SIZE, seed=seed)
            model = make_random_forest(seed, n_estimators=n_estimators, n_jobs=n_jobs).fit(
                past.iloc[holdout.train][audio_cols],
                past.iloc[holdout.train][TARGET_COLUMN].to_numpy(dtype=np.int64),
            )
            in_acc = float(
                (
                    model.predict(past.iloc[holdout.test][audio_cols])
                    == past.iloc[holdout.test][TARGET_COLUMN].to_numpy(dtype=np.int64)
                ).mean()
            )
            next_acc = float((model.predict(x_future) == y_future).mean())
            in_scores.append(in_acc)
            next_scores.append(next_acc)
            drops.append(in_acc - next_acc)

        transitions.append(
            {
                "transition": f"{train_decade}->{test_decade}",
                "train_tracks": len(past),
                "test_tracks": len(future),
                "in_decade": summary_dict(summarize_runs(in_scores)),
                "next_decade": summary_dict(summarize_runs(next_scores)),
                "drop": summary_dict(summarize_runs(drops)),
            }
        )

    return transitions


def run_instrumentalness_audit(
    recent_tracks: pd.DataFrame,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    n_estimators: int = FOREST_N_ESTIMATORS,
    n_repeats: int = 5,
    n_jobs: int = -1,
) -> dict[str, Any]:
    features_with_noise = [*AUDIO_FEATURES, "random_noise"]
    per_feature_scores: dict[str, list[float]] = {feat: [] for feat in features_with_noise}
    instrumentalness_first_count = 0

    vocal_y: list[NDArray[np.int64]] = []
    vocal_pred: list[NDArray[np.int64]] = []
    inst_y: list[NDArray[np.int64]] = []
    inst_pred: list[NDArray[np.int64]] = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        working = recent_tracks.copy()
        working["random_noise"] = rng.normal(0.0, 1.0, size=len(working))

        split = stratified_random_split(working, test_size=DEFAULT_TEST_SIZE, seed=seed)
        x_train = working.iloc[split.train][features_with_noise]
        y_train = working.iloc[split.train][TARGET_COLUMN].to_numpy(dtype=np.int64)
        x_test = working.iloc[split.test][features_with_noise]
        y_test = working.iloc[split.test][TARGET_COLUMN].to_numpy(dtype=np.int64)

        model = make_random_forest(seed, n_estimators=n_estimators, n_jobs=n_jobs).fit(x_train, y_train)
        perm = permutation_importance(
            model,
            x_test,
            y_test,
            n_repeats=n_repeats,
            random_state=seed,
            n_jobs=n_jobs,
        )
        means = np.asarray(perm.importances_mean, dtype=np.float64)
        for feat, val in zip(features_with_noise, means, strict=True):
            per_feature_scores[feat].append(float(val))

        top_feature = features_with_noise[int(np.argmax(means))]
        if top_feature == "instrumentalness":
            instrumentalness_first_count += 1

        # Slice analysis uses the clean 15-feature audio forest without the noise control column.
        audio_cols = list(AUDIO_FEATURES)
        clean_model = make_random_forest(seed, n_estimators=n_estimators, n_jobs=n_jobs).fit(
            recent_tracks.iloc[split.train][audio_cols],
            y_train,
        )
        preds = np.asarray(clean_model.predict(recent_tracks.iloc[split.test][audio_cols]), dtype=np.int64)
        inst_values = recent_tracks.iloc[split.test]["instrumentalness"].to_numpy(dtype=np.float64)
        vocal_mask = inst_values < INSTRUMENTALNESS_THRESHOLD
        vocal_y.append(y_test[vocal_mask])
        vocal_pred.append(preds[vocal_mask])
        inst_y.append(y_test[~vocal_mask])
        inst_pred.append(preds[~vocal_mask])

    ranked_importance = [
        {
            "feature": feat,
            **summary_dict(summarize_runs(vals)),
        }
        for feat, vals in per_feature_scores.items()
    ]
    ranked_importance.sort(key=lambda item: float(item["mean"]), reverse=True)

    def summarize_slice(y_parts: list[NDArray[np.int64]], pred_parts: list[NDArray[np.int64]]) -> dict[str, Any]:
        y_all = np.concatenate(y_parts)
        p_all = np.concatenate(pred_parts)
        rates = classification_rates(y_all, p_all)
        non_hits = rates.tn + rates.fp
        hits = rates.tp + rates.fn
        return {
            "songs": len(y_all),
            "hits": int(hits),
            "non_hits": int(non_hits),
            "hit_share": float(hits / len(y_all)) if len(y_all) > 0 else 0.0,
            "accuracy": rates.accuracy,
            "non_hit_false_positive_rate": float(rates.fp / non_hits) if non_hits > 0 else 0.0,
            "hit_miss_rate": float(rates.fn / hits) if hits > 0 else 0.0,
        }

    hits_mask = recent_tracks[TARGET_COLUMN] == 1
    return {
        "threshold": INSTRUMENTALNESS_THRESHOLD,
        "instrumentalness_rank_1_rate": float(instrumentalness_first_count / len(seeds)),
        "mean_instrumentalness_hits": float(recent_tracks.loc[hits_mask, "instrumentalness"].mean()),
        "mean_instrumentalness_non_hits": float(recent_tracks.loc[~hits_mask, "instrumentalness"].mean()),
        "permutation_importance": ranked_importance,
        "slices": {
            "vocal_under_0_01": summarize_slice(vocal_y, vocal_pred),
            "instrumental_0_01_plus": summarize_slice(inst_y, inst_pred),
        },
    }


def run_leakage_diagnostic(
    recent_with_artist: pd.DataFrame,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    n_estimators: int = FOREST_N_ESTIMATORS,
    n_jobs: int = -1,
) -> dict[str, Any]:
    feature_sets: dict[str, list[str]] = {
        "audio": list(AUDIO_FEATURES),
        "artist_only": list(ARTIST_FEATURES),
        "all_seventeen": list(ALL_FEATURES),
    }

    split_scores: dict[str, dict[str, list[float]]] = {
        "random": {name: [] for name in feature_sets},
        "by_artist": {name: [] for name in feature_sets},
    }
    by_artist_hit_shares: list[float] = []

    for seed in seeds:
        rand_split = stratified_random_split(recent_with_artist, test_size=DEFAULT_TEST_SIZE, seed=seed)
        group_split = grouped_artist_split(recent_with_artist, test_size=DEFAULT_TEST_SIZE, seed=seed)
        by_artist_hit_shares.append(float(recent_with_artist.iloc[group_split.test][TARGET_COLUMN].mean()))

        for split_name, split in (("random", rand_split), ("by_artist", group_split)):
            y_train = recent_with_artist.iloc[split.train][TARGET_COLUMN].to_numpy(dtype=np.int64)
            y_test = recent_with_artist.iloc[split.test][TARGET_COLUMN].to_numpy(dtype=np.int64)
            for set_name, cols in feature_sets.items():
                model = make_random_forest(seed, n_estimators=n_estimators, n_jobs=n_jobs).fit(
                    recent_with_artist.iloc[split.train][cols],
                    y_train,
                )
                acc = float((model.predict(recent_with_artist.iloc[split.test][cols]) == y_test).mean())
                split_scores[split_name][set_name].append(acc)

    # Temporal 2000s -> 2010s diagnostic.
    chrono = forward_decade_split(recent_with_artist, train_decades=("00s",), test_decade="10s")
    past = recent_with_artist.iloc[chrono.train].reset_index(drop=True)
    future = recent_with_artist.iloc[chrono.test].reset_index(drop=True)
    y_past = past[TARGET_COLUMN].to_numpy(dtype=np.int64)
    y_future = future[TARGET_COLUMN].to_numpy(dtype=np.int64)

    temporal_seed_scores: dict[str, list[float]] = {name: [] for name in feature_sets}
    for seed in seeds:
        for set_name, cols in feature_sets.items():
            model = make_random_forest(seed, n_estimators=n_estimators, n_jobs=n_jobs).fit(past[cols], y_past)
            temporal_seed_scores[set_name].append(float((model.predict(future[cols]) == y_future).mean()))

    # Reference-seed per-track breakdown on 2010s.
    ref_probs: dict[str, NDArray[np.float64]] = {}
    ref_rates: dict[str, dict[str, Any]] = {}
    for set_name, cols in feature_sets.items():
        model = make_random_forest(REFERENCE_SEED, n_estimators=n_estimators, n_jobs=n_jobs).fit(past[cols], y_past)
        probs = np.asarray(model.predict_proba(future[cols])[:, 1], dtype=np.float64)
        ref_probs[set_name] = probs
        ref_rates[set_name] = asdict(classification_rates(y_future, threshold_predictions(probs)))

    full_pred = threshold_predictions(ref_probs["all_seventeen"])
    audio_pred = threshold_predictions(ref_probs["audio"])
    mcnemar = asdict(exact_mcnemar(y_future, full_pred, audio_pred))

    seen_mask = repeat_artist_mask(past, future)
    past_label_by_artist = past.groupby(ARTIST_COLUMN)[TARGET_COLUMN].first()
    seen_artists = future.loc[seen_mask, ARTIST_COLUMN]
    same_label_rate = (
        float((future.loc[seen_mask, TARGET_COLUMN].to_numpy() == past_label_by_artist.loc[seen_artists].to_numpy()).mean())
        if bool(seen_mask.any())
        else 0.0
    )

    repeat_artists_summary = {
        "repeat_rows": int(seen_mask.sum()),
        "total_2010s_rows": len(future),
        "repeat_row_share": float(seen_mask.mean()),
        "distinct_2010s_artists": int(future[ARTIST_COLUMN].nunique()),
        "distinct_repeat_artists": int(seen_artists.nunique()),
        "same_label_rate": same_label_rate,
        "audio_repeat_accuracy": float((audio_pred[seen_mask] == y_future[seen_mask]).mean())
        if bool(seen_mask.any())
        else 0.0,
        "audio_unseen_accuracy": float((audio_pred[~seen_mask] == y_future[~seen_mask]).mean())
        if bool((~seen_mask).any())
        else 0.0,
        "all_seventeen_repeat_accuracy": float((full_pred[seen_mask] == y_future[seen_mask]).mean())
        if bool(seen_mask.any())
        else 0.0,
        "all_seventeen_unseen_accuracy": float((full_pred[~seen_mask] == y_future[~seen_mask]).mean())
        if bool((~seen_mask).any())
        else 0.0,
    }

    popularity = future["artist_popularity"].to_numpy(dtype=np.float64)
    popularity_fp: list[dict[str, Any]] = []
    for low, high in POPULARITY_BANDS:
        band = (y_future == 0) & (popularity >= low) & (popularity < high)
        band_total = int(band.sum())
        band_fp = int((full_pred[band] == 1).sum()) if band_total > 0 else 0
        popularity_fp.append(
            {
                "band": f"{low}-{high - 1}",
                "non_hits": band_total,
                "false_positives": band_fp,
                "false_positive_rate": float(band_fp / band_total) if band_total > 0 else 0.0,
            }
        )

    false_alarms = (y_future == 0) & (full_pred == 1)
    false_alarm_total = int(false_alarms.sum())
    false_alarms_unseen = int((false_alarms & ~seen_mask).sum())

    cutoff_sweep = [
        {
            "cutoff": cutoff,
            **asdict(classification_rates(y_future, threshold_predictions(ref_probs["all_seventeen"], cutoff))),
        }
        for cutoff in CUTOFF_THRESHOLDS
    ]

    spearman_res = spearmanr(
        recent_with_artist["artist_popularity"].to_numpy(dtype=np.float64),
        recent_with_artist["artist_followers"].to_numpy(dtype=np.float64),
    )

    return {
        "random_vs_by_artist": {
            split_name: {
                set_name: summary_dict(summarize_runs(vals))
                for set_name, vals in set_map.items()
            }
            for split_name, set_map in split_scores.items()
        },
        "by_artist_hit_share": {
            "mean": float(np.mean(by_artist_hit_shares)),
            "min": float(np.min(by_artist_hit_shares)),
            "max": float(np.max(by_artist_hit_shares)),
        },
        "paired": {
            "artist_only_memorization_drop": paired_dict(
                paired_difference_summary(
                    split_scores["random"]["artist_only"],
                    split_scores["by_artist"]["artist_only"],
                    test_fraction=DEFAULT_TEST_SIZE,
                )
            ),
            "artist_gain_random": paired_dict(
                paired_difference_summary(
                    split_scores["random"]["all_seventeen"],
                    split_scores["random"]["audio"],
                    test_fraction=DEFAULT_TEST_SIZE,
                )
            ),
            "artist_gain_by_artist": paired_dict(
                paired_difference_summary(
                    split_scores["by_artist"]["all_seventeen"],
                    split_scores["by_artist"]["audio"],
                    test_fraction=DEFAULT_TEST_SIZE,
                )
            ),
        },
        "temporal_00s_to_10s": {
            "multi_seed_accuracy": {
                set_name: summary_dict(summarize_runs(vals))
                for set_name, vals in temporal_seed_scores.items()
            },
            "reference_seed_42": ref_rates,
            "mcnemar_all_seventeen_vs_audio": mcnemar,
            "repeat_artists": repeat_artists_summary,
            "popularity_false_positives": popularity_fp,
            "false_alarms_total": false_alarm_total,
            "false_alarms_unseen_artists": false_alarms_unseen,
            "cutoff_sweep": cutoff_sweep,
        },
        "spearman_popularity_followers": float(spearman_res.statistic),
    }


def run_all_experiments(
    data_dir: Path,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    n_estimators: int = FOREST_N_ESTIMATORS,
    n_repeats: int = 5,
    n_jobs: int = -1,
) -> dict[str, Any]:
    all_tracks = load_decade_tracks(data_dir, decades=DECADES)
    recent_with_artist = load_recent_with_artist_metadata(data_dir)
    recent_audio = recent_with_artist.drop(columns=list(ARTIST_FEATURES))

    return {
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "config": {
            "seeds": list(seeds),
            "test_size": DEFAULT_TEST_SIZE,
            "n_estimators": n_estimators,
            "max_depth": FOREST_MAX_DEPTH,
            "permutation_repeats": n_repeats,
        },
        "dataset": {
            "total_tracks": len(all_tracks),
            "total_hits": int(all_tracks[TARGET_COLUMN].sum()),
            "recent_tracks": len(recent_with_artist),
            "recent_distinct_artists": int(recent_with_artist[ARTIST_COLUMN].nunique()),
        },
        "decision_time_baselines": run_decision_time_baselines(
            all_tracks,
            recent_audio,
            seeds=seeds,
            n_estimators=n_estimators,
            n_jobs=n_jobs,
        ),
        "forward_chaining": run_forward_chaining(
            all_tracks,
            seeds=seeds,
            n_estimators=n_estimators,
            n_jobs=n_jobs,
        ),
        "instrumentalness_audit": run_instrumentalness_audit(
            recent_audio,
            seeds=seeds,
            n_estimators=n_estimators,
            n_repeats=n_repeats,
            n_jobs=n_jobs,
        ),
        "leakage_diagnostic": run_leakage_diagnostic(
            recent_with_artist,
            seeds=seeds,
            n_estimators=n_estimators,
            n_jobs=n_jobs,
        ),
    }
