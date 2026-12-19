"""Deterministic matplotlib figure generation from benchmark summary JSON."""

from pathlib import Path
from typing import Any

import matplotlib

# Non-interactive backend prevents GUI window creation in headless CI and CLI runs.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    "FIGURE_FILENAMES",
    "generate_all_figures",
]

FIGURE_FILENAMES: tuple[str, ...] = (
    "decision_time_vs_leakage.png",
    "forward_chaining_drift.png",
    "audio_signal_and_slices.png",
    "post_hoc_popularity_bias.png",
)

# High-DPI raster output suitable for crisp README and technical report rendering.
FIGURE_DPI = 180

# Colorblind-safe engineering palette (blue, amber, slate, coral).
COLOR_PRIMARY = "#1d4ed8"
COLOR_SECONDARY = "#d97706"
COLOR_NEUTRAL = "#475569"
COLOR_ALERT = "#dc2626"
COLOR_TEAL = "#0f766e"


def apply_clean_style(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)


def plot_decision_time_vs_leakage(results: dict[str, Any], out_path: Path) -> None:
    diag = results["leakage_diagnostic"]["random_vs_by_artist"]
    labels = [
        "Audio only\n(15 decision-time)",
        "Artist only\n(2 post-hoc)",
        "All 17 features\n(audio + post-hoc)",
    ]
    keys = ["audio", "artist_only", "all_seventeen"]

    random_means = [100.0 * diag["random"][k]["mean"] for k in keys]
    random_err = [100.0 * (diag["random"][k]["ci_high"] - diag["random"][k]["mean"]) for k in keys]
    artist_means = [100.0 * diag["by_artist"][k]["mean"] for k in keys]
    artist_err = [100.0 * (diag["by_artist"][k]["ci_high"] - diag["by_artist"][k]["mean"]) for k in keys]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    bars_rand = ax.bar(
        x - width / 2,
        random_means,
        width,
        yerr=random_err,
        capsize=4,
        label="Random 80/20 split (artists overlap train/test)",
        color=COLOR_SECONDARY,
        edgecolor="#1e293b",
        linewidth=0.6,
    )
    bars_group = ax.bar(
        x + width / 2,
        artist_means,
        width,
        yerr=artist_err,
        capsize=4,
        label="Grouped by-artist split (unseen test artists)",
        color=COLOR_PRIMARY,
        edgecolor="#1e293b",
        linewidth=0.6,
    )

    for bars, errs in ((bars_rand, random_err), (bars_group, artist_err)):
        for bar, err in zip(bars, errs, strict=True):
            height = float(bar.get_height())
            ax.annotate(
                f"{height:.1f}%",
                xy=(float(bar.get_x()) + float(bar.get_width()) / 2.0, height + err + 0.45),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#0f172a",
            )

    drop_pts = 100.0 * (diag["random"]["artist_only"]["mean"] - diag["by_artist"]["artist_only"]["mean"])
    ax.annotate(
        f"-{drop_pts:.1f} pts when\nartists held out",
        xy=(1 + width / 2, artist_means[1] + artist_err[1] + 2.0),
        xytext=(1.08, 95.8),
        ha="center",
        fontsize=8.5,
        color=COLOR_ALERT,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": COLOR_ALERT, "lw": 1.2},
    )

    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Random vs. By-Artist Holdout on 2000-2019 Tracks (95% t CI)", pad=28)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(74, 99.5)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, fontsize=8.5)
    apply_clean_style(ax)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_forward_chaining_drift(results: dict[str, Any], out_path: Path) -> None:
    transitions = results["forward_chaining"]
    drift = results["decision_time_baselines"]["decade_drift"]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    t_labels = [entry["transition"] for entry in transitions]
    t_x = np.arange(len(t_labels))
    in_means = [100.0 * entry["in_decade"]["mean"] for entry in transitions]
    in_err = [100.0 * (entry["in_decade"]["ci_high"] - entry["in_decade"]["mean"]) for entry in transitions]
    next_means = [100.0 * entry["next_decade"]["mean"] for entry in transitions]
    next_err = [100.0 * (entry["next_decade"]["ci_high"] - entry["next_decade"]["mean"]) for entry in transitions]

    ax_left.errorbar(
        t_x,
        in_means,
        yerr=in_err,
        marker="o",
        linewidth=2.0,
        capsize=4,
        color=COLOR_PRIMARY,
        label="In-decade 20% holdout",
    )
    ax_left.errorbar(
        t_x,
        next_means,
        yerr=next_err,
        marker="s",
        linewidth=2.0,
        capsize=4,
        color=COLOR_ALERT,
        label="Next-decade transfer",
    )
    ax_left.set_title("Audio-Only Forward-Chaining Accuracy")
    ax_left.set_ylabel("Accuracy (%)")
    ax_left.set_xticks(t_x)
    ax_left.set_xticklabels(t_labels)
    ax_left.set_ylim(64, 90)
    ax_left.legend(frameon=False, loc="lower right")
    apply_clean_style(ax_left)

    decades = [entry["decade"] for entry in drift]
    d_x = np.arange(len(decades))
    ax_right.plot(
        d_x,
        [entry["acousticness_mean"] for entry in drift],
        marker="o",
        linewidth=2.0,
        color=COLOR_PRIMARY,
        label="Acousticness",
    )
    ax_right.plot(
        d_x,
        [entry["energy_mean"] for entry in drift],
        marker="s",
        linewidth=2.0,
        color=COLOR_SECONDARY,
        label="Energy",
    )
    ax_right.plot(
        d_x,
        [entry["danceability_mean"] for entry in drift],
        marker="^",
        linewidth=2.0,
        color=COLOR_TEAL,
        label="Danceability",
    )
    ax_right.set_title("Acoustic Distribution Drift Across Six Decades")
    ax_right.set_ylabel("Mean normalized feature value")
    ax_right.set_xticks(d_x)
    ax_right.set_xticklabels(decades)
    ax_right.set_ylim(0.1, 0.85)
    ax_right.legend(frameon=False, loc="best")
    apply_clean_style(ax_right)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_audio_signal_and_slices(results: dict[str, Any], out_path: Path) -> None:
    audit = results["instrumentalness_audit"]
    ranked = audit["permutation_importance"]

    top_rows = ranked[:8]
    noise_rows = [row for row in ranked if row["feature"] == "random_noise"]
    if noise_rows and all(row["feature"] != "random_noise" for row in top_rows):
        display_rows = [*top_rows[:7], noise_rows[0]]
    else:
        display_rows = top_rows

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    names = [row["feature"] for row in reversed(display_rows)]
    vals = [100.0 * float(row["mean"]) for row in reversed(display_rows)]
    errs = [100.0 * float(row["sd"]) for row in reversed(display_rows)]
    colors = [COLOR_NEUTRAL if name == "random_noise" else COLOR_PRIMARY for name in names]

    y_pos = np.arange(len(names))
    ax_left.barh(y_pos, vals, xerr=errs, capsize=3, color=colors, edgecolor="#1e293b", linewidth=0.5)
    ax_left.set_yticks(y_pos)
    ax_left.set_yticklabels(names)
    ax_left.set_xlabel("Accuracy drop when feature permuted (percentage points)")
    ax_left.set_title("Audio-Only Permutation Importance (with Noise Control)")
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)
    ax_left.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax_left.set_axisbelow(True)

    slices = audit["slices"]
    slice_labels = ["Vocal tracks\n(instrumentalness < 0.01)", "Instrumental tracks\n(instrumentalness >= 0.01)"]
    hit_shares = [
        100.0 * float(slices["vocal_under_0_01"]["hit_share"]),
        100.0 * float(slices["instrumental_0_01_plus"]["hit_share"]),
    ]
    fp_rates = [
        100.0 * float(slices["vocal_under_0_01"]["non_hit_false_positive_rate"]),
        100.0 * float(slices["instrumental_0_01_plus"]["non_hit_false_positive_rate"]),
    ]

    sx = np.arange(len(slice_labels))
    width = 0.34
    b1 = ax_right.bar(sx - width / 2, hit_shares, width, label="Actual Billboard hit rate", color=COLOR_TEAL)
    b2 = ax_right.bar(sx + width / 2, fp_rates, width, label="Non-hit false-positive rate", color=COLOR_ALERT)
    for bars in (b1, b2):
        for bar in bars:
            height = float(bar.get_height())
            ax_right.annotate(
                f"{height:.1f}%",
                xy=(float(bar.get_x()) + float(bar.get_width()) / 2.0, height + 1.2),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax_right.set_ylabel("Rate (%)")
    ax_right.set_title("Dataset Class Skew & Error Concentration by Slice")
    ax_right.set_xticks(sx)
    ax_right.set_xticklabels(slice_labels)
    ax_right.set_ylim(0, 82)
    ax_right.legend(frameon=False, loc="upper right")
    apply_clean_style(ax_right)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_post_hoc_popularity_bias(results: dict[str, Any], out_path: Path) -> None:
    temporal = results["leakage_diagnostic"]["temporal_00s_to_10s"]
    rep = temporal["repeat_artists"]
    pop_bands = temporal["popularity_false_positives"]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    categories = ["Repeat 2000s artists\nin 2010s", "Unseen 2010s\nartists"]
    audio_acc = [100.0 * rep["audio_repeat_accuracy"], 100.0 * rep["audio_unseen_accuracy"]]
    full_acc = [100.0 * rep["all_seventeen_repeat_accuracy"], 100.0 * rep["all_seventeen_unseen_accuracy"]]

    cx = np.arange(len(categories))
    width = 0.34
    b_audio = ax_left.bar(cx - width / 2, audio_acc, width, label="Audio only (decision-time)", color=COLOR_PRIMARY)
    b_full = ax_left.bar(cx + width / 2, full_acc, width, label="All 17 (+ post-hoc artist)", color=COLOR_SECONDARY)
    for bars in (b_audio, b_full):
        for bar in bars:
            height = float(bar.get_height())
            ax_left.annotate(
                f"{height:.1f}%",
                xy=(float(bar.get_x()) + float(bar.get_width()) / 2.0, height + 0.6),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax_left.set_ylabel("2010s accuracy (%)")
    ax_left.set_title("2000s -> 2010s Accuracy: Repeat vs. Unseen Artists")
    ax_left.set_xticks(cx)
    ax_left.set_xticklabels(categories)
    ax_left.set_ylim(72, 104)
    ax_left.legend(frameon=False, loc="upper right", fontsize=8.5)
    apply_clean_style(ax_left)

    band_labels = [entry["band"] for entry in pop_bands]
    band_rates = [100.0 * float(entry["false_positive_rate"]) for entry in pop_bands]
    bx = np.arange(len(band_labels))
    bars = ax_right.bar(bx, band_rates, width=0.55, color=COLOR_ALERT, edgecolor="#1e293b", linewidth=0.6)
    for bar, entry in zip(bars, pop_bands, strict=True):
        height = float(bar.get_height())
        ax_right.annotate(
            f"{height:.1f}%\n({entry['false_positives']}/{entry['non_hits']})",
            xy=(float(bar.get_x()) + float(bar.get_width()) / 2.0, height + 1.8),
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax_right.set_xlabel("2025 Spotify artist_popularity band")
    ax_right.set_ylabel("2010s non-hits misclassified as hits (%)")
    ax_right.set_title("False-Positive Rate on 2010s Flops by Post-Hoc Popularity")
    ax_right.set_xticks(bx)
    ax_right.set_xticklabels(band_labels)
    ax_right.set_ylim(0, 116)
    apply_clean_style(ax_right)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def generate_all_figures(results: dict[str, Any], figures_dir: Path) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        (figures_dir / FIGURE_FILENAMES[0], plot_decision_time_vs_leakage),
        (figures_dir / FIGURE_FILENAMES[1], plot_forward_chaining_drift),
        (figures_dir / FIGURE_FILENAMES[2], plot_audio_signal_and_slices),
        (figures_dir / FIGURE_FILENAMES[3], plot_post_hoc_popularity_bias),
    ]
    written: list[Path] = []
    for path, plot_fn in outputs:
        plot_fn(results, path)
        written.append(path)
    return written
