"""Checks the importance line, the 47.4 percent the forest's impurity importance gives the two artist features.

Impurity importance is measured on the training songs and favors features with many distinct values, and the two
artist features carry nearly the same signal. This script reproduces the notebook's shares first, then measures how
far they move over ten seeds, what a column of random numbers earns, and what permutation importance on the test
songs says, one column at a time and the artist pair shuffled together, on the random split and on the 2010s. Last, it splits the audio forest's errors at an instrumentalness of 0.01, to
test whether its lean toward calling hits comes from non-hits with vocals.

Run from the repo root:
    uv run --no-project --with scikit-learn==1.7.2 --with pandas==2.3.3 python models/importance_checks.py
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).with_name("importance_checks.txt")
AUDIO = ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness", "instrumentalness",
         "liveness", "valence", "tempo", "duration_ms", "time_signature", "chorus_hit", "sections"]
ARTIST = ["artist_popularity", "artist_followers"]
FULL = AUDIO + ARTIST
SEEDS = range(10)
REPEATS = 10


def load():
    frames = []
    for decade in ["00s", "10s"]:
        frame = pd.read_csv(ROOT / f"data/dataset-of-{decade}.csv")
        frame["decade"] = decade
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    cache = pickle.loads((ROOT / "data/artist_cache.pkl").read_bytes())
    for column in ARTIST:
        df[column] = [cache[uri][column] for uri in df["uri"]]
    return df


def forest(seed):
    return RandomForestClassifier(n_estimators=200, max_depth=25, random_state=seed, n_jobs=-1)


def pair_drop(model, test, features, seed):
    rng = np.random.default_rng(seed)
    y = test["target"].to_numpy()
    base = (model.predict(test[features]) == y).mean()
    drops = []
    for _ in range(REPEATS):
        shuffled = test[features].copy()
        shuffled[ARTIST] = test[ARTIST].to_numpy()[rng.permutation(len(test))]
        drops.append(base - (model.predict(shuffled) == y).mean())
    return np.mean(drops), np.std(drops, ddof=1)


def permutation_lines(model, test, features, seed, top):
    result = permutation_importance(model, test[features], test["target"], n_repeats=REPEATS, random_state=seed,
                                    n_jobs=-1)
    order = np.argsort(-result.importances_mean)[:top]
    return [f"    {features[i]:<18} {100 * result.importances_mean[i]:.2f} points, sd {100 * result.importances_std[i]:.2f}"
            for i in order]


def main():
    df = load()
    lines = [f"python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}",
             f"{len(df)} songs from 2000 to 2019, permutation importance as accuracy lost, {REPEATS} shuffles each", ""]

    train, test = train_test_split(df, test_size=0.2, stratify=df["target"], random_state=42)
    full = forest(42).fit(train[FULL], train["target"])
    audio = forest(42).fit(train[AUDIO], train["target"])
    full_share = pd.Series(full.feature_importances_, index=FULL)
    audio_share = pd.Series(audio.feature_importances_, index=AUDIO)
    lines += ["Seed 42, impurity importance, for parity with FINAL_REPORT.md (29.1, 18.3, 47.4; instrumentalness 23.7):",
              (f"  all seventeen: followers {100 * full_share['artist_followers']:.2f}, popularity "
              f"{100 * full_share['artist_popularity']:.2f}, together {100 * full_share[ARTIST].sum():.2f}"),
              (f"  audio: instrumentalness {100 * audio_share['instrumentalness']:.2f}, next "
              f"{audio_share.drop('instrumentalness').idxmax()} {100 * audio_share.drop('instrumentalness').max():.2f}"), ""]

    rng = np.random.default_rng(42)
    noisy = train.assign(random_column=rng.random(len(train)))
    noisy_test = test.assign(random_column=rng.random(len(test)))
    with_noise = forest(42).fit(noisy[FULL + ["random_column"]], noisy["target"])
    noise_share = pd.Series(with_noise.feature_importances_, index=FULL + ["random_column"])
    noise_rank = int((noise_share > noise_share["random_column"]).sum()) + 1
    noise_perm = permutation_importance(with_noise, noisy_test[FULL + ["random_column"]], noisy_test["target"],
                                        n_repeats=REPEATS, random_state=42, n_jobs=-1)
    lines += ["A column of random numbers, one value per song, added to all seventeen at seed 42:",
              (f"  impurity share {100 * noise_share['random_column']:.2f}, rank {noise_rank} of 18; "
              f"artist pair {100 * noise_share[ARTIST].sum():.2f}"),
              (f"  audio features under the random column: "
              f"{', '.join(f for f in AUDIO if noise_share[f] < noise_share['random_column']) or 'none'}"),
              (f"  permutation importance of the random column on the test songs "
              f"{100 * noise_perm.importances_mean[-1]:.2f} points"), ""]

    lines.append("Permutation importance on the seed-42 random split's 2,454 test songs:")
    lines.append("  all seventeen:")
    lines += permutation_lines(full, test, FULL, 42, 5)
    mean, sd = pair_drop(full, test, FULL, 42)
    lines.append(f"    artist pair shuffled together {100 * mean:.2f} points, sd {100 * sd:.2f}")
    lines.append("  audio:")
    lines += permutation_lines(audio, test, AUDIO, 42, 4)

    past, future = df[df["decade"] == "00s"], df[df["decade"] == "10s"]
    temporal = forest(42).fit(past[FULL], past["target"])
    temporal_audio = forest(42).fit(past[AUDIO], past["target"])
    temporal_share = pd.Series(temporal.feature_importances_, index=FULL)
    lines += ["", "Trained on the 2000s, permutation importance on the 6,398 songs of the 2010s:",
              (f"  impurity share of the pair {100 * temporal_share[ARTIST].sum():.2f} (followers "
              f"{100 * temporal_share['artist_followers']:.2f}, popularity {100 * temporal_share['artist_popularity']:.2f})"),
              "  all seventeen:"]
    lines += permutation_lines(temporal, future, FULL, 42, 5)
    mean, sd = pair_drop(temporal, future, FULL, 42)
    lines.append(f"    artist pair shuffled together {100 * mean:.2f} points, sd {100 * sd:.2f}")
    lines.append("  audio:")
    lines += permutation_lines(temporal_audio, future, AUDIO, 42, 4)

    records = []
    for seed in SEEDS:
        train, test = train_test_split(df, test_size=0.2, stratify=df["target"], random_state=seed)
        full = forest(seed).fit(train[FULL], train["target"])
        audio = forest(seed).fit(train[AUDIO], train["target"])
        full_perm = permutation_importance(full, test[FULL], test["target"], n_repeats=REPEATS, random_state=seed,
                                           n_jobs=-1)
        audio_perm = permutation_importance(audio, test[AUDIO], test["target"], n_repeats=REPEATS, random_state=seed,
                                            n_jobs=-1)
        records.append({
            "followers impurity": full.feature_importances_[FULL.index("artist_followers")],
            "popularity impurity": full.feature_importances_[FULL.index("artist_popularity")],
            "pair impurity": full.feature_importances_[-2:].sum(),
            "instrumentalness impurity, audio": audio.feature_importances_[AUDIO.index("instrumentalness")],
            "followers permutation": full_perm.importances_mean[FULL.index("artist_followers")],
            "popularity permutation": full_perm.importances_mean[FULL.index("artist_popularity")],
            "pair permutation": pair_drop(full, test, FULL, seed)[0],
            "instrumentalness permutation, audio": audio_perm.importances_mean[AUDIO.index("instrumentalness")],
            "instrumentalness first by permutation, audio": float(np.argmax(audio_perm.importances_mean)
                                                                  == AUDIO.index("instrumentalness")),
        })
    table = pd.DataFrame(records)
    lines += ["", "Ten seeds, each its own random split of 2000-2019, mean, sd, and range, in percent or points:"]
    for column in table.columns:
        values = 100 * table[column]
        lines.append(f"  {column:<46} {values.mean():.2f}  sd {values.std(ddof=1):.2f}  range {values.min():.2f} "
                     f"to {values.max():.2f}")

    slices = []
    for seed in SEEDS:
        train, test = train_test_split(df, test_size=0.2, stratify=df["target"], random_state=seed)
        called = forest(seed).fit(train[AUDIO], train["target"]).predict(test[AUDIO])
        y = test["target"].to_numpy()
        vocal = test["instrumentalness"].to_numpy() < 0.01
        for name, part in (("instrumentalness under 0.01", vocal), ("instrumentalness 0.01 or more", ~vocal)):
            slices.append({"slice": name, "songs": part.sum(), "hits": y[part].sum(), "non-hits": (1 - y[part]).sum(),
                           "false alarms": ((called == 1) & (y == 0) & part).sum(),
                           "misses": ((called == 0) & (y == 1) & part).sum()})
    totals = pd.DataFrame(slices).groupby("slice", sort=False).sum()
    lines += ["", "Audio forest, errors by instrumentalness, summed over the ten seeds' test sets:"]
    for name, row in totals.iterrows():
        lines.append(f"  {name}: {row['songs']} songs, {row['hits']} hits; non-hits called hits "
                     f"{row['false alarms']} of {row['non-hits']}, {100 * row['false alarms'] / row['non-hits']:.1f} "
                     f"percent; hits missed {row['misses']} of {row['hits']}, "
                     f"{100 * row['misses'] / row['hits']:.1f} percent")

    rho = spearmanr(df["artist_followers"], df["artist_popularity"]).statistic
    hits, misses = df[df["target"] == 1], df[df["target"] == 0]
    lines += ["", f"Spearman correlation of followers and popularity over {len(df)} songs: {rho:.3f}",
              (f"Distinct values: followers {df['artist_followers'].nunique()}, popularity "
              f"{df['artist_popularity'].nunique()}, key {df['key'].nunique()}, mode {df['mode'].nunique()}, "
              f"artist strings {df['artist'].nunique()}"),
              (f"Mean instrumentalness, 2000-2019: hits {hits['instrumentalness'].mean():.3f}, non-hits "
              f"{misses['instrumentalness'].mean():.3f}")]

    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
