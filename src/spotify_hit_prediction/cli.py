"""Command-line entry point for running benchmarks and regenerating tables and figures."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from spotify_hit_prediction.experiments import FOREST_N_ESTIMATORS, run_all_experiments
from spotify_hit_prediction.figures import generate_all_figures

__all__ = [
    "format_markdown_tables",
    "main",
]

DEFAULT_SEED_COUNT = 10
DEFAULT_PERM_REPEATS = 5


def pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def pts(value: float) -> str:
    sign = "+" if value >= 0.0 else ""
    return f"{sign}{100.0 * value:.2f}"


def format_ci(entry: dict[str, Any]) -> str:
    return f"{pct(entry['mean'])} (95% CI {pct(entry['ci_low'])} to {pct(entry['ci_high'])})"


def format_markdown_tables(results: dict[str, Any]) -> str:
    baselines = results["decision_time_baselines"]
    models = baselines["models"]
    paired = baselines["paired"]
    forward = results["forward_chaining"]
    audit = results["instrumentalness_audit"]
    leakage = results["leakage_diagnostic"]
    temporal = leakage["temporal_00s_to_10s"]
    rep = temporal["repeat_artists"]
    meta = results["dataset"]
    versions = results["versions"]

    lines: list[str] = [
        "# Benchmark Tables",
        "",
        f"Generated with NumPy {versions['numpy']}, pandas {versions['pandas']}, "
        f"scikit-learn {versions['scikit_learn']}. "
        f"Dataset: {meta['total_tracks']:,} tracks ({meta['total_hits']:,} hits), "
        f"{meta['recent_tracks']:,} tracks from 2000-2019 across {meta['recent_distinct_artists']:,} artists.",
        "",
        "## Decision-Time Audio Baselines (Fixed 2000-2019 Test Splits)",
        "",
        "| Model | Accuracy (Mean and 95% t CI) | SD |",
        "| --- | --- | --- |",
        "| Majority class baseline | 50.00% | 0.00 |",
        f"| Logistic Regression (audio, 2000-2019) | {format_ci(models['logistic_2000_2019'])} | {100.0 * models['logistic_2000_2019']['sd']:.2f} |",
        f"| Random Forest (audio, trained 1960-2019) | {format_ci(models['rf_all_decades'])} | {100.0 * models['rf_all_decades']['sd']:.2f} |",
        f"| Random Forest (audio, trained 2000-2019) | {format_ci(models['rf_2000_2019'])} | {100.0 * models['rf_2000_2019']['sd']:.2f} |",
        f"| HistGradientBoosting (audio, trained 2000-2019) | {format_ci(models['hgb_2000_2019'])} | {100.0 * models['hgb_2000_2019']['sd']:.2f} |",
        "",
        "Paired differences across seeds (percentage points):",
        f"- Era segmentation (`rf_2000_2019 - rf_all_decades`): {pts(paired['era_segmentation_gain']['mean_diff'])} "
        f"(t CI {pts(paired['era_segmentation_gain']['t_ci_low'])} to {pts(paired['era_segmentation_gain']['t_ci_high'])}, "
        f"Nadeau-Bengio CI {pts(paired['era_segmentation_gain']['nb_ci_low'])} to {pts(paired['era_segmentation_gain']['nb_ci_high'])}, "
        f"wins {paired['era_segmentation_gain']['wins']}/{paired['era_segmentation_gain']['n']})",
        f"- HistGradientBoosting vs. Random Forest (`hgb_2000_2019 - rf_2000_2019`): {pts(paired['hgb_vs_rf']['mean_diff'])} "
        f"(Nadeau-Bengio CI {pts(paired['hgb_vs_rf']['nb_ci_low'])} to {pts(paired['hgb_vs_rf']['nb_ci_high'])}, "
        f"wins {paired['hgb_vs_rf']['wins']}/{paired['hgb_vs_rf']['n']})",
        "",
        "## Decade Forward-Chaining (Audio Only)",
        "",
        "| Transition | In-Decade Holdout | Next-Decade Transfer | Drop (pts) |",
        "| --- | --- | --- | --- |",
    ]

    for row in forward:
        lines.append(
            f"| {row['transition']} | {format_ci(row['in_decade'])} | "
            f"{format_ci(row['next_decade'])} | {pts(-row['drop']['mean'])} |"
        )

    vocal = audit["slices"]["vocal_under_0_01"]
    inst = audit["slices"]["instrumental_0_01_plus"]
    lines.extend(
        [
            "",
            "## Audio Signal & Instrumentalness Slices",
            "",
            f"- `instrumentalness` ranked #1 by permutation importance on "
            f"{100.0 * audit['instrumentalness_rank_1_rate']:.0f}% of seeds.",
            f"- Mean instrumentalness (2000-2019): hits {audit['mean_instrumentalness_hits']:.3f}, "
            f"non-hits {audit['mean_instrumentalness_non_hits']:.3f}.",
            f"- Vocal slice (`instrumentalness < 0.01`): {vocal['songs']:,} pooled test songs, "
            f"{pct(vocal['hit_share'])} hits, {pct(vocal['non_hit_false_positive_rate'])} non-hit false-positive rate.",
            f"- Instrumental slice (`instrumentalness >= 0.01`): {inst['songs']:,} pooled test songs, "
            f"{pct(inst['hit_share'])} hits, {pct(inst['non_hit_false_positive_rate'])} non-hit false-positive rate.",
            "",
            "## Post-Hoc Artist Metadata Leakage Diagnostic",
            "",
            "| Feature Set | Random 80/20 Split | Grouped By-Artist Split |",
            "| --- | --- | --- |",
            f"| Audio only (15 decision-time) | {format_ci(leakage['random_vs_by_artist']['random']['audio'])} | {format_ci(leakage['random_vs_by_artist']['by_artist']['audio'])} |",
            f"| Artist only (2 post-hoc) | {format_ci(leakage['random_vs_by_artist']['random']['artist_only'])} | {format_ci(leakage['random_vs_by_artist']['by_artist']['artist_only'])} |",
            f"| All 17 (audio + post-hoc) | {format_ci(leakage['random_vs_by_artist']['random']['all_seventeen'])} | {format_ci(leakage['random_vs_by_artist']['by_artist']['all_seventeen'])} |",
            "",
            f"- `artist_only` memorization drop (`random - by_artist`): "
            f"{pts(leakage['paired']['artist_only_memorization_drop']['mean_diff'])} pts "
            f"(Nadeau-Bengio CI {pts(leakage['paired']['artist_only_memorization_drop']['nb_ci_low'])} to "
            f"{pts(leakage['paired']['artist_only_memorization_drop']['nb_ci_high'])}).",
            f"- Spearman correlation (`artist_popularity`, `artist_followers`): {leakage['spearman_popularity_followers']:.3f}.",
            f"- 2000s -> 2010s multi-seed accuracy: audio {format_ci(temporal['multi_seed_accuracy']['audio'])}, "
            f"artist only {format_ci(temporal['multi_seed_accuracy']['artist_only'])}, "
            f"all 17 {format_ci(temporal['multi_seed_accuracy']['all_seventeen'])}.",
            f"- 2010s repeat artists from 2000s: {rep['repeat_rows']:,}/{rep['total_2010s_rows']:,} rows "
            f"({pct(rep['repeat_row_share'])}), {pct(rep['same_label_rate'])} keep the same label. "
            f"Audio accuracy: {pct(rep['audio_repeat_accuracy'])} repeat vs. {pct(rep['audio_unseen_accuracy'])} unseen. "
            f"All 17 accuracy: {pct(rep['all_seventeen_repeat_accuracy'])} repeat vs. {pct(rep['all_seventeen_unseen_accuracy'])} unseen.",
            "",
            "| 2025 Popularity Band | 2010s Non-Hits | False Positives | False-Positive Rate |",
            "| --- | --- | --- | --- |",
        ]
    )

    for band in temporal["popularity_false_positives"]:
        lines.append(
            f"| {band['band']} | {band['non_hits']} | {band['false_positives']} | {pct(band['false_positive_rate'])} |"
        )

    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spotify-hit-prediction",
        description="Run decision-time audio benchmarks and post-hoc artist leakage diagnostics.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_all = subparsers.add_parser("run-all", help="Run all experiments, write tables, and regenerate figures.")
    run_all.add_argument("--data-dir", type=Path, default=Path("data"))
    run_all.add_argument("--results-dir", type=Path, default=Path("results"))
    run_all.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    run_all.add_argument("--seeds", type=int, default=DEFAULT_SEED_COUNT)
    run_all.add_argument("--n-estimators", type=int, default=FOREST_N_ESTIMATORS)
    run_all.add_argument("--n-repeats", type=int, default=DEFAULT_PERM_REPEATS)
    run_all.add_argument("--n-jobs", type=int, default=-1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run-all":
        seeds = tuple(range(args.seeds))
        results = run_all_experiments(
            args.data_dir,
            seeds=seeds,
            n_estimators=args.n_estimators,
            n_repeats=args.n_repeats,
            n_jobs=args.n_jobs,
        )
        args.results_dir.mkdir(parents=True, exist_ok=True)
        (args.results_dir / "benchmark_summary.json").write_text(
            json.dumps(results, indent=2) + "\n",
            encoding="utf-8",
        )
        (args.results_dir / "benchmark_tables.md").write_text(
            format_markdown_tables(results),
            encoding="utf-8",
        )
        generate_all_figures(results, args.figures_dir)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
