# Pre-Release Audio Prediction vs. Post-Hoc Artist Leakage on Billboard Hot 100 Tracks

**Kevin Rutledge**

## 1. Question and Scope

Published benchmarks on the Kaggle Spotify Hit Predictor dataset routinely report 85% accuracy from audio features and 90%+ accuracy once Spotify artist popularity and follower counts are added. Those numbers hide two evaluation failures that break down when the model is applied to pre-release A&R screening:

1. **Test-set shift:** Comparing an all-decades model scored on 1960–2019 songs against a modern-era model scored only on 2000–2019 songs conflates training-window curation with an easier evaluation slice.
2. **Post-hoc target leakage and artist memorization:** Spotify API `artist_popularity` and `artist_followers` fetched years after release encode the chart success the model is supposed to predict, and random train/test splits place songs by the same artist on both sides of the boundary.

This study separates the two regimes cleanly on 41,106 balanced tracks (20,553 Billboard Hot 100 hits and 20,553 non-hits across 1960–2019, including 12,270 tracks across 5,873 distinct artists in 2000–2019). Every metric is reproduced from committed inputs via `uv run --locked spotify-hit-prediction run-all` (NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0) and saved in [results/benchmark_summary.json](../results/benchmark_summary.json).

## 2. Pre-Release Audio Benchmarks

### Fixed-Test Era Segmentation and Model Family Comparison

To isolate training-window effects without shifting the test distribution, all four models below are evaluated on the exact same 20% stratified 2000–2019 test split (`2,454` tracks) across 10 fixed seeds (`0..9`). For the pooled 1960–2019 forest, the seed's 2000–2019 test indices are excluded from training before fitting.

| Model (15 audio features) | Accuracy (Mean and 95% t CI) | SD (pts) |
| --- | --- | --- |
| Majority baseline | 50.00% | 0.00 |
| Logistic Regression (trained 2000–2019) | 81.09% (80.57% to 81.61%) | 0.72 |
| Random Forest (trained 1960–2019) | 82.00% (81.40% to 82.60%) | 0.84 |
| Random Forest (trained 2000–2019) | 84.61% (84.15% to 85.08%) | 0.65 |
| HistGradientBoosting (trained 2000–2019) | 84.47% (84.10% to 84.84%) | 0.52 |

Paired comparisons across the 10 seeds use the Nadeau and Bengio (2003) variance correction to account for overlapping training sets across resampled splits:

- **Non-linearity (`Random Forest - Logistic Regression`):** **+3.52** percentage points (Nadeau–Bengio 95% CI +2.85 to +4.20, wins 10 of 10 seeds).
- **Era segmentation (`Random Forest 2000–2019 - Random Forest 1960–2019`):** **+2.61** percentage points (t CI +2.35 to +2.88, Nadeau–Bengio CI +2.11 to +3.11, wins 10 of 10 seeds). Earlier single-split comparisons overstated this gain at +6.5 points because they compared a 1960–2019 test score (78.9%) against a 2000–2019 test score (85.4%).
- **Tree family (`HistGradientBoosting - Random Forest`):** **-0.14** percentage points (Nadeau–Bengio CI -0.71 to +0.43, wins 4 of 10 seeds). Bagged and boosted trees converge to the same audio ceiling once the training window matches the target era.

### Decade Forward-Chaining and Acoustic Drift

Training an audio-only Random Forest on 80% of decade `t` (10 seeds) and scoring both on the held-out 20% of decade `t` and on the full next decade `t+1` measures temporal transfer under production drift:

| Transition | In-Decade Holdout | Next-Decade Transfer | Drop (pts) |
| --- | --- | --- | --- |
| 60s -> 70s | 77.24% (76.71% to 77.78%) | 68.20% (67.74% to 68.66%) | -9.04 |
| 70s -> 80s | 77.88% (77.07% to 78.68%) | 75.44% (75.27% to 75.61%) | -2.43 |
| 80s -> 90s | 80.80% (80.29% to 81.32%) | 77.55% (77.42% to 77.67%) | -3.26 |
| 90s -> 00s | 85.07% (84.44% to 85.71%) | 81.52% (81.37% to 81.66%) | -3.56 |
| 00s -> 10s | 85.53% (84.96% to 86.11%) | 82.18% (81.97% to 82.39%) | -3.35 |

Across the six decades, mean `acousticness` drops from `0.616` (1960s) to `0.214` (2000s), mean `loudness` rises from `-12.03` dB to `-7.45` dB, and mean `energy` climbs from `0.445` to `0.695`. The sharpest transfer drop occurs at `60s -> 70s` (-9.04 pts), coinciding with the largest drop in acousticness (`0.616` to `0.434`). From the 1970s onward, decade-to-decade transfer loses 2.4 to 3.6 percentage points.

<p align="center">
  <img src="figures/forward_chaining_drift.png" alt="Forward-chaining accuracy across decades alongside mean acousticness, loudness, and energy drift" width="800" />
  <br />
  <em>Fig. 1. Audio Random Forest accuracy on in-decade holdouts vs. next-decade transfer (1960s through 2010s) alongside acoustic feature drift across decades.</em>
</p>

## 3. Why Audio Reaches ~82–84% on This Dataset

Peer-reviewed audio-only hit prediction studies on homogeneous commercial releases typically plateau around 55% to 70% accuracy, reflecting path-dependent social contagion ([Salganik et al., 2006](https://doi.org/10.1126/science.1121066)). Permutation importance with a synthetic standard-normal noise control column explains why accuracy sits higher on this Kaggle benchmark:

| Feature | Permutation Drop (pts, 10 seeds) | 95% t CI (pts) |
| --- | --- | --- |
| `instrumentalness` | +12.89 | +12.63 to +13.16 |
| `loudness` | +5.05 | +4.57 to +5.54 |
| `danceability` | +3.91 | +3.56 to +4.26 |
| `energy` | +3.25 | +2.89 to +3.60 |
| `duration_ms` | +2.66 | +2.38 to +2.95 |
| `acousticness` | +2.39 | +1.98 to +2.80 |
| `valence` | +1.03 | +0.83 to +1.23 |
| `random_noise` (control) | +0.03 | -0.08 to +0.14 |

`instrumentalness` ranks first on 10 of 10 seeds, while `chorus_hit`, `time_signature`, `sections`, and `key` sit at or below the random noise control. Pooling the 10 test splits (`24,540` scored track evaluations) by an `instrumentalness` cutoff of `0.01` exposes the negative-class structure:

- **Instrumental slice (`instrumentalness >= 0.01`, `7,174` songs):** Only **7.21%** (`517`) are hits. The audio forest achieves **93.49%** accuracy with a **0.50%** false-positive rate on non-hits, while missing **83.95%** of the rare instrumental hits.
- **Vocal slice (`instrumentalness < 0.01`, `17,366` songs):** **67.68%** (`11,753`) are hits. Accuracy drops to **80.95%**, and **41.23%** of vocal non-hits are misclassified as hits.

The model separates non-commercial instrumental catalog tracks from vocal pop tracks with high confidence, while struggling to separate charting vocal singles from non-charting vocal tracks.

<p align="center">
  <img src="figures/audio_signal_and_slices.png" alt="Permutation importance of audio features against random noise control and error rates across instrumental vs. vocal slices" width="800" />
  <br />
  <em>Fig. 2. Permutation importance across 10 seeds against a random noise control (left) and accuracy vs. false-positive rate across instrumental and vocal slices (right).</em>
</p>

## 4. Post-Hoc Artist Metadata Leakage Diagnostic

To audit what happens when retrospective Spotify API artist attributes (`artist_popularity` and `artist_followers`, fetched in November 2025, Spearman correlation `0.960`) are appended to 2000–2019 tracks, we compare random 80/20 splits against grouped splits that hold every track of a test artist out of training.

| Feature Set | Random 80/20 Split | Grouped By-Artist Split |
| --- | --- | --- |
| Audio only (15 pre-release) | 84.61% (84.15% to 85.08%) | 83.91% (83.20% to 84.63%) |
| Artist metadata only (2 post-hoc) | 92.31% (92.02% to 92.60%) | 80.85% (79.44% to 82.25%) |
| All 17 (audio + post-hoc) | 90.80% (90.49% to 91.11%) | 89.92% (88.76% to 91.08%) |

Two distinct leakage mechanisms appear:

1. **Artist-identity memorization on random splits:** Because `artist_followers` takes thousands of unique values and repeats identically across every song by the same artist, a deep forest trained on just two artist columns memorizes individual artists at **92.31%**, outperforming the full 17-feature forest (**90.80%**). Enforcing zero artist overlap collapses `artist_only` by **11.46 percentage points** (Nadeau–Bengio 95% CI -13.86 to -9.06, 10 of 10 seeds) to **80.85%**, below the pre-release audio baseline (**83.91%**). Audio only loses just 0.70 points under artist grouping.
2. **Retrospective popularity leakage across decades (2000s -> 2010s):** Training on all 5,872 tracks from 2000–2009 and scoring on all 6,398 tracks from 2010–2019 produces **82.43%** (95% CI 82.34% to 82.52%) for audio only, **81.37%** for artist metadata only, and **89.37%** (95% CI 89.30% to 89.43%) for all 17 features (seed-42 exact McNemar `643` vs. `201` discordant songs, `p = 1.3e-54`). Disaggregating the 2010s predictions shows why that 89.4% headline cannot be treated as pre-release forecasting:
   - **Repeat artists carry persistent labels:** `1,466` of `6,398` 2010s tracks (`22.91%`, spanning `402` of `3,355` distinct 2010s artists) belong to artists present in the 2000s data, and **99.45%** share the exact same binary chart label. The 17-feature model scores **96.86%** on repeat artists vs. **87.31%** on unseen 2010s artists (`88.74%` vs. `80.76%` for audio only).
   - **False positives track 2025 fame:** Among the `3,199` 2010s non-hits, the 17-feature model's false-positive rate climbs monotonically with 2025 Spotify `artist_popularity`: `3.10%` (`48/1,546`) for popularity `0–39`, `14.88%` (`167/1,122`) for `40–59`, `56.80%` (`288/507`) for `60–79`, and **100.00%** (`24/24`) for `80–100`. Of `527` total false alarms at threshold `0.5`, `490` come from unseen 2010s artists.

<p align="center">
  <img src="figures/post_hoc_popularity_bias.png" alt="2000s to 2010s repeat vs. unseen artist accuracy and false-positive rate rising with 2025 Spotify artist popularity" width="800" />
  <br />
  <em>Fig. 3. Accuracy split across repeat vs. unseen 2010s artists and monotonic false-positive growth on 2010s non-hits binned by 2025 Spotify artist popularity.</em>
</p>

Threshold calibration on the 2010s predictions confirms that the default `0.5` cutoff skews toward positive predictions (`55.97%` called hits vs. `50.00%` base rate):

| Cutoff (All 17, Seed 42) | Accuracy | Precision | Recall | Specificity | Called Hits |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 89.50% | 85.28% | 95.47% | 83.53% | 55.97% |
| 0.6 | 90.28% | 88.29% | 92.87% | 87.68% | 52.59% |
| 0.7 | 89.56% | 90.21% | 88.75% | 90.37% | 49.19% |

## 5. Limitations and Practical Takeaway

- **Binary label coarseness:** Any single-week Billboard Hot 100 entry at #100 shares the same positive label as a multi-week #1 single.
- **Missing pre-release context:** Point-in-time historical follower counts (at release date, not years later), playlist pitching, sync placements, and short-form video traction are absent from this dataset.
- **Practical takeaway:** Use the pre-release audio pipeline as a fast coarse screen (roughly 82%–84% on this dataset, dominated by filtering out instrumental non-commercial tracks) and treat retrospective API artist metrics strictly as an upper-bound leakage diagnostic unless point-in-time pre-release artist snapshots are logged before release.

## References

- Nadeau, C., & Bengio, Y. (2003). Inference for the Generalization Error. *Machine Learning*, 52(3), 239–281.
- Salganik, M. J., Dodds, P. S., & Watts, D. J. (2006). Experimental Study of Inequality and Unpredictability in an Artificial Cultural Market. *Science*, 311(5762), 854–856.
- Dataset: [The Spotify Hit Predictor Dataset (1960–2019)](https://www.kaggle.com/datasets/theoverman/the-spotify-hit-predictor-dataset).
