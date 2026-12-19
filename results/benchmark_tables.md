# Benchmark Tables

Generated with NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0. Dataset: 41,106 tracks (20,553 hits), 12,270 tracks from 2000-2019 across 5,873 artists.

## Decision-Time Audio Baselines (Fixed 2000-2019 Test Splits)

| Model | Accuracy (Mean and 95% t CI) | SD |
| --- | --- | --- |
| Majority class baseline | 50.00% | 0.00 |
| Logistic Regression (audio, 2000-2019) | 81.09% (95% CI 80.57% to 81.61%) | 0.72 |
| Random Forest (audio, trained 1960-2019) | 82.00% (95% CI 81.40% to 82.60%) | 0.84 |
| Random Forest (audio, trained 2000-2019) | 84.61% (95% CI 84.15% to 85.08%) | 0.65 |
| HistGradientBoosting (audio, trained 2000-2019) | 84.47% (95% CI 84.10% to 84.84%) | 0.52 |

Paired differences across seeds (percentage points):
- Era segmentation (`rf_2000_2019 - rf_all_decades`): +2.61 (t CI +2.35 to +2.88, Nadeau-Bengio CI +2.11 to +3.11, wins 10/10)
- HistGradientBoosting vs. Random Forest (`hgb_2000_2019 - rf_2000_2019`): -0.14 (Nadeau-Bengio CI -0.71 to +0.43, wins 4/10)

## Decade Forward-Chaining (Audio Only)

| Transition | In-Decade Holdout | Next-Decade Transfer | Drop (pts) |
| --- | --- | --- | --- |
| 60s->70s | 77.24% (95% CI 76.71% to 77.78%) | 68.20% (95% CI 67.74% to 68.66%) | -9.04 |
| 70s->80s | 77.88% (95% CI 77.07% to 78.68%) | 75.44% (95% CI 75.27% to 75.61%) | -2.43 |
| 80s->90s | 80.80% (95% CI 80.29% to 81.32%) | 77.55% (95% CI 77.42% to 77.67%) | -3.26 |
| 90s->00s | 85.07% (95% CI 84.44% to 85.71%) | 81.52% (95% CI 81.37% to 81.66%) | -3.56 |
| 00s->10s | 85.53% (95% CI 84.96% to 86.11%) | 82.18% (95% CI 81.97% to 82.39%) | -3.35 |

## Audio Signal & Instrumentalness Slices

- `instrumentalness` ranked #1 by permutation importance on 100% of seeds.
- Mean instrumentalness (2000-2019): hits 0.007, non-hits 0.309.
- Vocal slice (`instrumentalness < 0.01`): 17,366 pooled test songs, 67.68% hits, 41.23% non-hit false-positive rate.
- Instrumental slice (`instrumentalness >= 0.01`): 7,174 pooled test songs, 7.21% hits, 0.50% non-hit false-positive rate.

## Post-Hoc Artist Metadata Leakage Diagnostic

| Feature Set | Random 80/20 Split | Grouped By-Artist Split |
| --- | --- | --- |
| Audio only (15 decision-time) | 84.61% (95% CI 84.15% to 85.08%) | 83.91% (95% CI 83.20% to 84.63%) |
| Artist only (2 post-hoc) | 92.31% (95% CI 92.02% to 92.60%) | 80.85% (95% CI 79.44% to 82.25%) |
| All 17 (audio + post-hoc) | 90.80% (95% CI 90.49% to 91.11%) | 89.92% (95% CI 88.76% to 91.08%) |

- `artist_only` memorization drop (`random - by_artist`): +11.46 pts (Nadeau-Bengio CI +9.06 to +13.86).
- Spearman correlation (`artist_popularity`, `artist_followers`): 0.960.
- 2000s -> 2010s multi-seed accuracy: audio 82.43% (95% CI 82.34% to 82.52%), artist only 81.37% (95% CI 81.21% to 81.53%), all 17 89.37% (95% CI 89.30% to 89.43%).
- 2010s repeat artists from 2000s: 1,466/6,398 rows (22.91%), 99.45% keep the same label. Audio accuracy: 88.74% repeat vs. 80.76% unseen. All 17 accuracy: 96.86% repeat vs. 87.31% unseen.

| 2025 Popularity Band | 2010s Non-Hits | False Positives | False-Positive Rate |
| --- | --- | --- | --- |
| 0-39 | 1546 | 48 | 3.10% |
| 40-59 | 1122 | 167 | 14.88% |
| 60-79 | 507 | 288 | 56.80% |
| 80-100 | 24 | 24 | 100.00% |
