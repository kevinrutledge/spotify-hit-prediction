"""Measures how much of the artist step is the artist rather than the song.

A random split puts songs by the same artist on both sides, so a forest can learn the artist from followers and
popularity. A split grouped by artist holds every song of a test artist out of training. Both run over ten seeds on
2000 to 2019 with the hand-set forest, for the audio features, the two artist features alone, and all seventeen.

Run from the repo root:
    uv run --no-project --with scikit-learn==1.7.2 --with pandas==2.3.3 python models/artist_checks.py
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).with_name("artist_checks.txt")
AUDIO = ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness", "instrumentalness",
         "liveness", "valence", "tempo", "duration_ms", "time_signature", "chorus_hit", "sections"]
ARTIST = ["artist_popularity", "artist_followers"]
SETS = {"audio": AUDIO, "artist only": ARTIST, "all seventeen": AUDIO + ARTIST}
SEEDS = range(10)
T_975_DF9 = 2.262


def load():
    df = pd.concat([pd.read_csv(ROOT / f"data/dataset-of-{d}.csv") for d in ["00s", "10s"]], ignore_index=True)
    cache = pickle.load(open(ROOT / "data/artist_cache.pkl", "rb"))
    for column in ARTIST:
        df[column] = [cache[uri][column] for uri in df["uri"]]
    return df


def forest(seed):
    return RandomForestClassifier(n_estimators=200, max_depth=25, random_state=seed, n_jobs=-1)


def mean_ci(values):
    values = np.array(values)
    half = T_975_DF9 * values.std(ddof=1) / np.sqrt(len(values))
    return f"{100 * values.mean():.2f}, 95% CI {100 * (values.mean() - half):.2f} to {100 * (values.mean() + half):.2f}"


def main():
    df = load()
    results = {(split, name): [] for split in ("random", "by artist") for name in SETS}
    hit_share = []
    for seed in SEEDS:
        random_train, random_test = train_test_split(df.index, test_size=0.2, stratify=df["target"], random_state=seed)
        group_train, group_test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                                       .split(df, df["target"], groups=df["artist"]))
        group_train, group_test = df.index[group_train], df.index[group_test]
        hit_share.append(df.loc[group_test, "target"].mean())
        for split, train, test in (("random", random_train, random_test), ("by artist", group_train, group_test)):
            for name, features in SETS.items():
                model = forest(seed).fit(df.loc[train, features], df.loc[train, "target"])
                results[(split, name)].append(float((model.predict(df.loc[test, features]) == df.loc[test, "target"]).mean()))

    lines = [f"python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}",
             f"{len(df)} songs, {df['artist'].nunique()} artists, ten seeds, accuracy mean with a 95% t interval", ""]
    for (split, name), values in results.items():
        lines.append(f"  {split:<10} {name:<14} {mean_ci(values)}")
    lines += ["", f"  hit share of the by-artist test sets: {100 * np.mean(hit_share):.1f} percent, "
                  f"range {100 * min(hit_share):.1f} to {100 * max(hit_share):.1f}"]
    gap = np.array(results[("random", "all seventeen")]) - np.array(results[("by artist", "all seventeen")])
    lines.append(f"  all seventeen, random minus by artist: {mean_ci(gap)}")
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
