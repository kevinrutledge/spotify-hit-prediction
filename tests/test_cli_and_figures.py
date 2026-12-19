"""Tests for figure generation and end-to-end CLI execution."""

import json
from pathlib import Path

from spotify_hit_prediction.cli import main
from spotify_hit_prediction.data import ARTIST_FEATURES, DECADES
from spotify_hit_prediction.figures import FIGURE_FILENAMES
from tests.test_experiments import make_synthetic_tracks


def write_synthetic_dataset(data_dir: Path) -> None:
    df = make_synthetic_tracks(rows_per_decade=40, seed=11)
    for decade in DECADES:
        part = df[df["decade"] == decade].drop(columns=["decade", *ARTIST_FEATURES])
        part.to_csv(data_dir / f"dataset-of-{decade}.csv", index=False)

    recent = df[df["decade"].isin(["00s", "10s"])]
    meta = recent[["uri", *ARTIST_FEATURES]].drop_duplicates(subset=["uri"])
    meta.to_csv(data_dir / "artist_metadata.csv", index=False)


def test_cli_run_all_writes_json_markdown_and_figures(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"
    data_dir.mkdir()
    write_synthetic_dataset(data_dir)

    exit_code = main(
        [
            "run-all",
            "--data-dir",
            str(data_dir),
            "--results-dir",
            str(results_dir),
            "--figures-dir",
            str(figures_dir),
            "--seeds",
            "2",
            "--n-estimators",
            "20",
            "--n-repeats",
            "2",
            "--n-jobs",
            "1",
        ]
    )

    assert exit_code == 0

    summary_path = results_dir / "benchmark_summary.json"
    tables_path = results_dir / "benchmark_tables.md"
    assert summary_path.is_file()
    assert tables_path.is_file()

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["dataset"]["total_tracks"] == 240
    assert "decision_time_baselines" in payload
    assert "leakage_diagnostic" in payload

    tables_text = tables_path.read_text(encoding="utf-8")
    assert "Decision-Time Audio Baselines" in tables_text
    assert "Post-Hoc Artist Metadata Leakage Diagnostic" in tables_text

    for filename in FIGURE_FILENAMES:
        figure_path = figures_dir / filename
        assert figure_path.is_file()
        assert figure_path.stat().st_size > 1_000
