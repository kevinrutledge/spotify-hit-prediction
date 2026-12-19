"""Classification rates, multi-seed intervals, Nadeau-Bengio corrections, and exact McNemar tests."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binomtest, t

__all__ = [
    "ClassificationRates",
    "IntervalSummary",
    "McNemarResult",
    "PairedComparison",
    "bootstrap_accuracy_ci",
    "classification_rates",
    "exact_mcnemar",
    "paired_difference_summary",
    "summarize_runs",
    "threshold_predictions",
]

# Default decision threshold matching scikit-learn RandomForestClassifier.predict tie-breaking.
DEFAULT_THRESHOLD = 0.5
DEFAULT_CONFIDENCE = 0.95


@dataclass(frozen=True)
class ClassificationRates:
    accuracy: float
    precision: float
    recall: float
    specificity: float
    f1: float
    tp: int
    fp: int
    fn: int
    tn: int
    called_hit_rate: float


@dataclass(frozen=True)
class IntervalSummary:
    mean: float
    sd: float
    ci_low: float
    ci_high: float
    min_value: float
    max_value: float
    n: int


@dataclass(frozen=True)
class PairedComparison:
    mean_diff: float
    sd_diff: float
    t_ci_low: float
    t_ci_high: float
    nb_ci_low: float
    nb_ci_high: float
    wins: int
    ties: int
    losses: int
    n: int


@dataclass(frozen=True)
class McNemarResult:
    first_only: int
    second_only: int
    p_value: float


def safe_ratio(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def threshold_predictions(
    probabilities: NDArray[np.float64],
    threshold: float = DEFAULT_THRESHOLD,
) -> NDArray[np.int64]:
    # Strict '>' matches sklearn's RandomForestClassifier.predict, which assigns 0.5 ties to class 0.
    return np.asarray((probabilities > threshold).astype(np.int64), dtype=np.int64)


def classification_rates(
    y_true: NDArray[np.int64],
    y_pred: NDArray[np.int64],
) -> ClassificationRates:
    if len(y_true) == 0:
        raise ValueError("y_true must not be empty")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    total = len(y_true)

    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    if precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)

    return ClassificationRates(
        accuracy=safe_ratio(tp + tn, total),
        precision=precision,
        recall=recall,
        specificity=safe_ratio(tn, tn + fp),
        f1=f1,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        called_hit_rate=safe_ratio(tp + fp, total),
    )


def summarize_runs(
    values: Sequence[float],
    *,
    confidence: float = DEFAULT_CONFIDENCE,
) -> IntervalSummary:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n < 2:
        raise ValueError("At least two observations are required for a t confidence interval")

    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    alpha = 1.0 - confidence
    t_crit = float(t.ppf(1.0 - alpha / 2.0, df=n - 1))
    half = t_crit * sd / float(np.sqrt(n))

    return IntervalSummary(
        mean=mean,
        sd=sd,
        ci_low=mean - half,
        ci_high=mean + half,
        min_value=float(arr.min()),
        max_value=float(arr.max()),
        n=n,
    )


def paired_difference_summary(
    first: Sequence[float],
    second: Sequence[float],
    *,
    test_fraction: float,
    confidence: float = DEFAULT_CONFIDENCE,
) -> PairedComparison:
    if len(first) != len(second):
        raise ValueError("first and second sequences must have equal length")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must lie strictly between 0 and 1")

    diffs = np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)
    n = len(diffs)
    if n < 2:
        raise ValueError("At least two paired runs are required")

    mean_diff = float(diffs.mean())
    sd_diff = float(diffs.std(ddof=1))
    alpha = 1.0 - confidence
    t_crit = float(t.ppf(1.0 - alpha / 2.0, df=n - 1))

    naive_se = sd_diff / float(np.sqrt(n))
    # Nadeau & Bengio (2003) variance inflation accounts for training-set overlap across resampled splits.
    overlap_ratio = test_fraction / (1.0 - test_fraction)
    nb_se = sd_diff * float(np.sqrt(1.0 / n + overlap_ratio))

    wins = int((diffs > 0.0).sum())
    ties = int((diffs == 0.0).sum())
    losses = int((diffs < 0.0).sum())

    return PairedComparison(
        mean_diff=mean_diff,
        sd_diff=sd_diff,
        t_ci_low=mean_diff - t_crit * naive_se,
        t_ci_high=mean_diff + t_crit * naive_se,
        nb_ci_low=mean_diff - t_crit * nb_se,
        nb_ci_high=mean_diff + t_crit * nb_se,
        wins=wins,
        ties=ties,
        losses=losses,
        n=n,
    )


def exact_mcnemar(
    y_true: NDArray[np.int64],
    first_pred: NDArray[np.int64],
    second_pred: NDArray[np.int64],
) -> McNemarResult:
    first_ok = first_pred == y_true
    second_ok = second_pred == y_true
    first_only = int((first_ok & ~second_ok).sum())
    second_only = int((~first_ok & second_ok).sum())
    discordant = first_only + second_only
    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(binomtest(min(first_only, second_only), discordant).pvalue)
    return McNemarResult(first_only=first_only, second_only=second_only, p_value=p_value)


def bootstrap_accuracy_ci(
    y_true: NDArray[np.int64],
    y_pred: NDArray[np.int64],
    *,
    groups: NDArray[np.str_] | None = None,
    n_draws: int = 2000,
    seed: int = 42,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    correct = (y_true == y_pred).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_draws, dtype=np.float64)

    if groups is None:
        n = len(correct)
        for i in range(n_draws):
            idx = rng.integers(0, n, size=n)
            draws[i] = float(correct[idx].mean())
    else:
        unique_groups, inverse = np.unique(groups, return_inverse=True)
        group_counts = np.bincount(inverse).astype(np.float64)
        group_correct = np.bincount(inverse, weights=correct)
        n_groups = len(unique_groups)
        for i in range(n_draws):
            sampled = rng.integers(0, n_groups, size=n_groups)
            draws[i] = float(group_correct[sampled].sum() / group_counts[sampled].sum())

    alpha = 1.0 - confidence
    low, high = np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (float(low), float(high))
