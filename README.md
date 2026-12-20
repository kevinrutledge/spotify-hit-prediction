# Spotify Hit Prediction

Reproducible benchmarks on the 41,106-track Billboard Hot 100 Spotify dataset (1960–2019), separating pre-release audio classification from a diagnostic audit of post-hoc Spotify artist metadata leakage and artist memorization.

## Key Findings

1. **Pre-release audio models reach 83.9% on unseen artists and 82.4% on future decades.** On 2000–2019 tracks across 10 fixed seeds, a Random Forest trained only on 15 Spotify audio features achieves **84.61%** on random splits, **83.91%** (95% CI 83.20% to 84.63%) when whole artists are held out, and **82.43%** (95% CI 82.34% to 82.52%) when trained on the 2000s and tested on the 2010s (**80.76%** on unseen 2010s artists).
2. **Restricting training to the modern era adds +2.61 percentage points, while switching tree families adds nothing.** On identical 2000–2019 test splits across 10 paired seeds, dropping 1960–1999 tracks lifts Random Forest accuracy from **82.00%** to **84.61%** (**+2.61** pts, Nadeau–Bengio 95% CI +2.11 to +3.11, winning 10 of 10 seeds). `HistGradientBoostingClassifier` scores **84.47%** (**-0.14** pts vs. Random Forest, Nadeau–Bengio CI -0.71 to +0.43), confirming that data curation drives the gain rather than model family.
3. **Post-hoc Spotify artist metadata leaks future fame and memorizes artists.** Fetching `artist_popularity` and `artist_followers` from the Spotify API years after chart release yields **92.31%** accuracy with those two columns alone on random splits, beating all 17 features (**90.80%**). Holding out whole artists drops the two-feature model by **11.46 percentage points** to **80.85%** (Nadeau–Bengio CI -13.86 to -9.06), below audio only (**83.91%**). On the 2000s-to-2010s split, 100% (`24/24`) of 2010s non-hits from artists with 2025 popularity 80+ trigger false positives.
4. **Audio accuracy on this dataset relies heavily on vocal vs. instrumental separation.** `instrumentalness` ranks first by permutation importance on 10 of 10 seeds (**12.89** percentage points lost when shuffled, vs. **0.03** points for a random noise control). Tracks with `instrumentalness >= 0.01` are 92.8% non-hits, whereas vocal tracks (`< 0.01`) carry a **41.23%** false-positive rate among non-hits.

<p align="center">
  <img src="docs/figures/decision_time_vs_leakage.png" alt="Random split vs. grouped artist holdout accuracy comparing audio features and post-hoc Spotify artist metadata" width="800" />
  <br />
  <em>Fig. 1. Accuracy across random 80/20 splits, grouped artist holdouts, and 2000s to 2010s transfer for pre-release audio vs. post-hoc Spotify artist metadata (10 seeds, 95% t CI).</em>
</p>

## Benchmark Summary

All numbers below come directly from [results/benchmark_tables.md](results/benchmark_tables.md) and [results/benchmark_summary.json](results/benchmark_summary.json) (NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, 10 seeds).

### Pre-Release Audio Baselines (Fixed 2000–2019 Test Splits)

| Model | Features | Accuracy (Mean and 95% t CI) |
| --- | --- | --- |
| Majority class | None | 50.00% |
| Logistic Regression (2000–2019) | 15 audio | 81.09% (80.57% to 81.61%) |
| Random Forest (trained 1960–2019) | 15 audio | 82.00% (81.40% to 82.60%) |
| Random Forest (trained 2000–2019) | 15 audio | 84.61% (84.15% to 85.08%) |
| HistGradientBoosting (trained 2000–2019) | 15 audio | 84.47% (84.10% to 84.84%) |

### Leakage & Memorization Diagnostic (2000–2019, 10 Seeds)

| Feature Set | Random 80/20 Split | Grouped By-Artist Split | 2000s -> 2010s Transfer |
| --- | --- | --- | --- |
| Audio only (15 pre-release) | 84.61% (84.15% to 85.08%) | 83.91% (83.20% to 84.63%) | 82.43% (82.34% to 82.52%) |
| Artist metadata only (2 post-hoc) | 92.31% (92.02% to 92.60%) | 80.85% (79.44% to 82.25%) | 81.37% (81.21% to 81.53%) |
| All 17 (audio + post-hoc) | 90.80% (90.49% to 91.11%) | 89.92% (88.76% to 91.08%) | 89.37% (89.30% to 89.43%) |

Full methodology, decade forward-chaining tables, error slices, and citations live in [docs/report.md](docs/report.md).

## Repository Layout

```text
spotify-hit-prediction/
├── data/
│   ├── artist_metadata.csv         # Plain CSV cache of 12,135 track URIs with Nov 2025 Spotify artist metrics
│   └── manifest.json               # Exact SHA-256 checksums and row counts for the six Kaggle decade CSVs
├── src/spotify_hit_prediction/
│   ├── data.py                     # Schema-validated track and artist CSV loaders
│   ├── splits.py                   # Stratified random, grouped-by-artist, and strict forward-decade splitters
│   ├── evaluation.py               # Rates, t and Nadeau-Bengio intervals, exact McNemar, cluster bootstrap
│   ├── experiments.py              # Reproducible decision-time and leakage diagnostic runners
│   ├── figures.py                  # Deterministic matplotlib chart generator
│   └── cli.py                      # Command-line runner (`spotify-hit-prediction run-all`)
├── tests/                          # Unit and end-to-end tests (pytest)
├── results/                        # Generated JSON and Markdown benchmark tables
└── docs/
    ├── report.md                   # Technical analysis report
    └── figures/                    # Generated PNG figures
```

## Quick Start

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run --locked pytest -q
uv run --locked ruff check
uv run --locked mypy
```

To reproduce all tables in `results/` and regenerate every chart in `docs/figures/`, download the Kaggle CSVs into `data/` (verified against `data/manifest.json`) and run the CLI:

```bash
kaggle datasets download -d theoverman/the-spotify-hit-predictor-dataset -p data --unzip
uv run --locked spotify-hit-prediction run-all
```

## Dataset & License

Track audio features and Billboard Hot 100 labels come from [theoverman/the-spotify-hit-predictor-dataset](https://www.kaggle.com/datasets/theoverman/the-spotify-hit-predictor-dataset) (41,106 balanced tracks across six decades). Post-hoc artist metadata (`data/artist_metadata.csv`) was retrieved from the Spotify Web API in November 2025 strictly to audit target leakage and artist memorization.

Code and documentation are released under the [MIT License](LICENSE).
