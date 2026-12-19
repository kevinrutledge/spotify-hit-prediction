"""Tests for classification metrics, paired intervals, and exact McNemar statistics."""

import numpy as np
import pytest

from spotify_hit_prediction.evaluation import (
    bootstrap_accuracy_ci,
    classification_rates,
    exact_mcnemar,
    paired_difference_summary,
    summarize_runs,
    threshold_predictions,
)


def test_threshold_predictions_breaks_ties_to_negative_class() -> None:
    probs = np.array([0.49, 0.50, 0.5001, 0.90], dtype=np.float64)
    preds = threshold_predictions(probs, threshold=0.5)
    assert preds.tolist() == [0, 0, 1, 1]


def test_classification_rates_computes_confusion_and_rates() -> None:
    y_true = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)
    y_pred = np.array([1, 1, 0, 1, 0, 0], dtype=np.int64)

    rates = classification_rates(y_true, y_pred)
    assert rates.tp == 2
    assert rates.fp == 1
    assert rates.fn == 1
    assert rates.tn == 2
    assert rates.accuracy == pytest.approx(4 / 6)
    assert rates.precision == pytest.approx(2 / 3)
    assert rates.recall == pytest.approx(2 / 3)
    assert rates.specificity == pytest.approx(2 / 3)
    assert rates.f1 == pytest.approx(2 / 3)
    assert rates.called_hit_rate == pytest.approx(3 / 6)


def test_summarize_runs_computes_exact_t_interval() -> None:
    values = [0.80, 0.82, 0.84, 0.86, 0.88]
    summary = summarize_runs(values)

    assert summary.n == 5
    assert summary.mean == pytest.approx(0.84)
    assert summary.sd == pytest.approx(np.std(values, ddof=1))
    assert summary.ci_low < summary.mean < summary.ci_high
    assert summary.min_value == pytest.approx(0.80)
    assert summary.max_value == pytest.approx(0.88)


def test_paired_difference_summary_nadeau_bengio_is_wider_than_naive_t() -> None:
    first = [0.85, 0.86, 0.84, 0.87, 0.85, 0.86, 0.85, 0.84, 0.86, 0.85]
    second = [0.82, 0.83, 0.82, 0.83, 0.82, 0.84, 0.82, 0.82, 0.83, 0.83]

    comp = paired_difference_summary(first, second, test_fraction=0.2)
    assert comp.wins == 10
    assert comp.ties == 0
    assert comp.losses == 0
    assert comp.mean_diff > 0.02
    assert (comp.nb_ci_high - comp.nb_ci_low) > (comp.t_ci_high - comp.t_ci_low)


def test_exact_mcnemar_counts_discordant_pairs() -> None:
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 0], dtype=np.int64)
    first_pred = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 1], dtype=np.int64)
    second_pred = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 0], dtype=np.int64)

    result = exact_mcnemar(y_true, first_pred, second_pred)
    assert result.first_only == 4
    assert result.second_only == 1
    assert 0.0 < result.p_value <= 1.0


def test_bootstrap_accuracy_ci_handles_song_and_cluster_draws() -> None:
    y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0], dtype=np.int64)
    y_pred = np.array([1, 0, 0, 0, 1, 0, 1, 1], dtype=np.int64)
    groups = np.array(["A", "A", "B", "B", "C", "C", "D", "D"])

    song_lo, song_hi = bootstrap_accuracy_ci(y_true, y_pred, n_draws=300, seed=42)
    artist_lo, artist_hi = bootstrap_accuracy_ci(y_true, y_pred, groups=groups, n_draws=300, seed=42)

    assert 0.0 <= song_lo <= 0.75 <= song_hi <= 1.0
    assert 0.0 <= artist_lo <= 0.75 <= artist_hi <= 1.0
