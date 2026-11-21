"""Tests whether the two data steps are outside the noise, songs paired and songs clustered by artist.

The two models of each step score the same test songs, so the paired McNemar test applies, and songs by one artist
share a label, so a bootstrap that resamples whole artists shows how much that clustering widens an interval. The
years step is also run with the all-decades pool cut down to the recent pool's row count, so the comparison is the
era and not the number of rows. The notebook's seed 42 comes first, then ten seeds with the plain t interval and the
Nadeau and Bengio corrected one, since the ten training sets overlap.

Run from the repo root:
    uv run --no-project --with scikit-learn==1.7.2 --with pandas==2.3.3 python models/significance_checks.py
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).with_name("significance_checks.txt")
DECADES = ["60s", "70s", "80s", "90s", "00s", "10s"]
AUDIO = ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness", "instrumentalness",
         "liveness", "valence", "tempo", "duration_ms", "time_signature", "chorus_hit", "sections"]
ARTIST = ["artist_popularity", "artist_followers"]
SEEDS = range(10)
BOOTSTRAPS = 2000
T_975_DF9 = 2.262
TEST_OVER_TRAIN = 2454 / 9816


def load():
    frames = []
    for decade in DECADES:
        frame = pd.read_csv(ROOT / f"data/dataset-of-{decade}.csv")
        frame["decade"] = decade
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    cache = pickle.loads((ROOT / "data/artist_cache.pkl").read_bytes())
    recent = df["decade"].isin(["00s", "10s"])
    for column in ARTIST:
        df.loc[recent, column] = [cache[uri][column] for uri in df.loc[recent, "uri"]]
    return df, recent


def forest(seed):
    return RandomForestClassifier(n_estimators=200, max_depth=25, random_state=seed, n_jobs=-1)


def correct(train, test, features, seed):
    model = forest(seed).fit(train[features], train["target"])
    return model.predict(test[features]) == test["target"].to_numpy()


def mcnemar(first, second):
    first_only = int((first & ~second).sum())
    second_only = int((~first & second).sum())
    p = binomtest(min(first_only, second_only), first_only + second_only).pvalue
    return f"{first_only} against {second_only}, exact McNemar p {p:.1e}"


def bootstrap(values, artists, rng):
    """Percentile intervals on a mean over test songs, resampling songs and resampling whole artists."""
    codes, groups = np.unique(artists, return_inverse=True)
    sums = np.bincount(groups, weights=values)
    counts = np.bincount(groups)
    by_song = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(BOOTSTRAPS)]
    by_artist = []
    for _ in range(BOOTSTRAPS):
        drawn = rng.integers(0, len(codes), len(codes))
        by_artist.append(sums[drawn].sum() / counts[drawn].sum())
    song_low, song_high = np.percentile(by_song, [2.5, 97.5])
    artist_low, artist_high = np.percentile(by_artist, [2.5, 97.5])
    return (f"songs {100 * song_low:.2f} to {100 * song_high:.2f}, whole artists {100 * artist_low:.2f} to "
            f"{100 * artist_high:.2f}, {len(codes)} artists, {BOOTSTRAPS} draws")


def intervals(differences):
    d = np.array(differences)
    mean, sd = d.mean(), d.std(ddof=1)
    plain = T_975_DF9 * sd / np.sqrt(len(d))
    corrected = T_975_DF9 * sd * np.sqrt(1 / len(d) + TEST_OVER_TRAIN)
    return (f"{100 * mean:+.2f} points, sd {100 * sd:.2f}, min {100 * d.min():+.2f}, wins {int((d > 0).sum())} of "
            f"{len(d)}, t CI {100 * (mean - plain):+.2f} to {100 * (mean + plain):+.2f}, Nadeau-Bengio CI "
            f"{100 * (mean - corrected):+.2f} to {100 * (mean + corrected):+.2f}")


def main():
    df, recent = load()
    rng = np.random.default_rng(42)
    lines = [f"python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}", ""]

    _full_train, full_test = train_test_split(df, test_size=0.2, stratify=df["target"], random_state=42)
    train, test = train_test_split(df[recent], test_size=0.2, stratify=df.loc[recent, "target"], random_state=42)
    shared = len(set(full_test.index) & set(test.index))
    lines += [f"Seed 42: stage one's {len(full_test)} test songs and stage two's {len(test)} share {shared} songs", ""]

    all_decades = df.drop(index=test.index)
    subsample = all_decades.sample(n=len(train), random_state=42)
    audio = correct(train, test, AUDIO, 42)
    with_artist = correct(train, test, AUDIO + ARTIST, 42)
    artist_only = correct(train, test, ARTIST, 42)
    years_all = correct(all_decades, test, AUDIO, 42)
    years_sub = correct(subsample, test, AUDIO, 42)
    artists = test["artist"].to_numpy()
    lines += ["Seed 42, the notebook's 2,454 stage-two test songs, accuracy:",
              f"  hand-set audio, trained on 2000-2019 ({len(train)} rows)  {100 * audio.mean():.2f}",
              f"  hand-set audio, trained on all decades ({len(all_decades)} rows)  {100 * years_all.mean():.2f}",
              f"  hand-set audio, all decades cut to {len(subsample)} rows  {100 * years_sub.mean():.2f}",
              f"  all seventeen  {100 * with_artist.mean():.2f}",
              f"  artist features alone  {100 * artist_only.mean():.2f}",
              "Paired on those songs, songs only the first model gets right against only the second:",
              f"  years, 2000-2019 against all decades: {mcnemar(audio, years_all)}",
              f"  artist step, all seventeen against audio: {mcnemar(with_artist, audio)}",
              f"  artist features alone against all seventeen: {mcnemar(artist_only, with_artist)}",
              "95% bootstrap intervals:",
              f"  audio accuracy: {bootstrap(audio.astype(float), artists, rng)}",
              f"  years difference: {bootstrap(audio.astype(float) - years_all, artists, rng)}",
              f"  artist step difference: {bootstrap(with_artist.astype(float) - audio, artists, rng)}", ""]

    rows = []
    for seed in SEEDS:
        train, test = train_test_split(df[recent], test_size=0.2, stratify=df.loc[recent, "target"],
                                       random_state=seed)
        all_decades = df.drop(index=test.index)
        rows.append({
            "2000-2019": correct(train, test, AUDIO, seed).mean(),
            "all decades": correct(all_decades, test, AUDIO, seed).mean(),
            "all decades, same row count": correct(all_decades.sample(n=len(train), random_state=seed), test, AUDIO,
                                                   seed).mean(),
            "all seventeen": correct(train, test, AUDIO + ARTIST, seed).mean(),
            "artist only": correct(train, test, ARTIST, seed).mean(),
        })
    table = pd.DataFrame(rows)
    lines += ["Ten seeds, each its own split of 2000-2019, hand-set forest, mean and sd:"]
    for column in table.columns:
        lines.append(f"  {column:<28} {100 * table[column].mean():.2f}  sd {100 * table[column].std(ddof=1):.2f}")
    lines += ["Paired differences:",
              f"  years, against all decades:              {intervals(table['2000-2019'] - table['all decades'])}",
              (f"  years, against all decades cut to size:  "
              f"{intervals(table['2000-2019'] - table['all decades, same row count'])}"),
              (f"  row count, all decades minus cut to size: "
              f"{intervals(table['all decades'] - table['all decades, same row count'])}"),
              f"  artist step:                             {intervals(table['all seventeen'] - table['2000-2019'])}",
              f"  artist only minus all seventeen:         {intervals(table['artist only'] - table['all seventeen'])}"]

    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
