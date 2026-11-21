"""Separates the three changes the notebook's stages mix, each scored on one fixed test set.

Stage one trained the library-default forest on 1960 to 2019 and scored it on a split of all decades. Stage two
trained a 200-tree, depth-25 forest on 2000 to 2019 and scored it on a split of those years alone. The step between
them changes the training years, the test set, and the forest at once. Here every comparison is paired on the same
2000 to 2019 test songs within a seed, each of ten seeds draws its own split, and every difference is reported as
a mean with a 95 percent t interval.

Run from the repo root:
    uv run --no-project --with scikit-learn==1.7.2 --with pandas==2.3.3 python models/fixed_test_ablation.py
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).with_name("fixed_test_ablation.txt")
DECADES = ["60s", "70s", "80s", "90s", "00s", "10s"]
AUDIO = ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness", "instrumentalness",
         "liveness", "valence", "tempo", "duration_ms", "time_signature", "chorus_hit", "sections"]
ARTIST = ["artist_popularity", "artist_followers"]
SEEDS = range(10)
T_975_DF9 = 2.262


def load():
    frames = []
    for decade in DECADES:
        frame = pd.read_csv(ROOT / f"data/dataset-of-{decade}.csv")
        frame["decade"] = decade
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    cache = pickle.load(open(ROOT / "data/artist_cache.pkl", "rb"))
    recent = df["decade"].isin(["00s", "10s"])
    for column in ARTIST:
        df.loc[recent, column] = [cache[uri][column] for uri in df.loc[recent, "uri"]]
    return df, recent


def default_forest(seed):
    return RandomForestClassifier(random_state=seed, n_jobs=-1)


def hand_set_forest(seed):
    return RandomForestClassifier(n_estimators=200, max_depth=25, random_state=seed, n_jobs=-1)


def accuracy(model, train, test, features):
    model.fit(train[features], train["target"])
    return float((model.predict(test[features]) == test["target"]).mean())


def interval(values):
    values = np.array(values)
    half = T_975_DF9 * values.std(ddof=1) / np.sqrt(len(values))
    return f"{100 * values.mean():+.2f} points, 95% CI {100 * (values.mean() - half):+.2f} to {100 * (values.mean() + half):+.2f}"


def main():
    df, recent = load()
    lines = [f"python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}", ""]

    full_train, full_test = train_test_split(df, test_size=0.2, stratify=df["target"], random_state=42)
    recent_train, recent_test = train_test_split(df[recent], test_size=0.2, stratify=df.loc[recent, "target"],
                                                 random_state=42)
    stage_one = accuracy(default_forest(42), full_train, full_test, AUDIO)
    stage_two = accuracy(hand_set_forest(42), recent_train, recent_test, AUDIO)
    stage_three = accuracy(hand_set_forest(42), recent_train, recent_test, AUDIO + ARTIST)
    lines += ["The notebook's stages at seed 42, for parity with FINAL_REPORT.md (78.91, 85.4, 90.8):",
              f"  stage one   {100 * stage_one:.2f}  default forest, 1960-2019, test {len(full_test)} songs of all decades",
              f"  stage two   {100 * stage_two:.2f}  hand-set forest, 2000-2019, test {len(recent_test)} songs",
              f"  stage three {100 * stage_three:.2f}  stage two plus the two artist features", ""]

    rows = []
    for seed in SEEDS:
        train_recent, test = train_test_split(df[recent], test_size=0.2, stratify=df.loc[recent, "target"],
                                              random_state=seed)
        train_all = df.drop(index=test.index)
        rows.append({
            "default, all decades": accuracy(default_forest(seed), train_all, test, AUDIO),
            "default, 2000-2019": accuracy(default_forest(seed), train_recent, test, AUDIO),
            "hand-set, all decades": accuracy(hand_set_forest(seed), train_all, test, AUDIO),
            "hand-set, 2000-2019": accuracy(hand_set_forest(seed), train_recent, test, AUDIO),
            "hand-set, 2000-2019, artist": accuracy(hand_set_forest(seed), train_recent, test, AUDIO + ARTIST),
        })
    table = pd.DataFrame(rows)
    lines += ["Ten seeds, each drawing its own 20 percent split of 2000-2019 (2,454 songs), every row of a seed scored on that split, mean and sd:"]
    for column in table.columns:
        lines.append(f"  {column:<30} {100 * table[column].mean():.2f}  sd {100 * table[column].std(ddof=1):.2f}")
    lines += ["", "Paired differences, each seed's pair on that seed's test set:",
              f"  training years, hand-set forest:  {interval(table['hand-set, 2000-2019'] - table['hand-set, all decades'])}",
              f"  training years, default forest:   {interval(table['default, 2000-2019'] - table['default, all decades'])}",
              f"  forest settings, 2000-2019:       {interval(table['hand-set, 2000-2019'] - table['default, 2000-2019'])}",
              f"  artist features, hand-set forest: {interval(table['hand-set, 2000-2019, artist'] - table['hand-set, 2000-2019'])}",
              "", "Seed 42 as the notebook split it, the test set's share of the stage-one-to-two step:"]

    model = default_forest(42).fit(full_train[AUDIO], full_train["target"])
    recent_part = full_test[full_test["decade"].isin(["00s", "10s"])]
    on_recent = float((model.predict(recent_part[AUDIO]) == recent_part["target"]).mean())
    lines += [f"  stage one's forest on all {len(full_test)} test songs {100 * stage_one:.2f}, "
              f"on its {len(recent_part)} test songs from 2000-2019 {100 * on_recent:.2f}"]

    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
