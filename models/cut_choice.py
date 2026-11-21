"""Picks the first training decade on validation songs, so the cut at 2000 is chosen without the test set.

The notebook cut the training years at 2000 from decade means of the audio features. Here each of ten seeds holds out
a test split of 2000 to 2019 first, then holds 20 percent of the remaining recent songs out as validation. A forest
trained from each candidate first decade, with the validation and test songs removed, is scored on the validation
songs, the best cut is kept, and only that cut is scored on the test songs.

Run from the repo root:
    uv run --no-project --with scikit-learn==1.7.2 --with pandas==2.3.3 python models/cut_choice.py
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).with_name("cut_choice.txt")
DECADES = ["60s", "70s", "80s", "90s", "00s", "10s"]
CUTS = {"1960": DECADES, "1970": DECADES[1:], "1980": DECADES[2:], "1990": DECADES[3:], "2000": DECADES[4:]}
AUDIO = ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness", "instrumentalness",
         "liveness", "valence", "tempo", "duration_ms", "time_signature", "chorus_hit", "sections"]
SEEDS = range(10)


def accuracy(train, test, seed):
    model = RandomForestClassifier(n_estimators=200, max_depth=25, random_state=seed, n_jobs=-1)
    model.fit(train[AUDIO], train["target"])
    return (model.predict(test[AUDIO]) == test["target"]).mean()


def main():
    frames = []
    for decade in DECADES:
        frame = pd.read_csv(ROOT / f"data/dataset-of-{decade}.csv")
        frame["decade"] = decade
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    recent = df[df["decade"].isin(["00s", "10s"])]
    lines = [f"python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}",
             "Hand-set forest on the audio features; validation accuracy by first training decade, then the pick on test:",
             ""]
    picks, validation_table, test_scores = [], [], []
    for seed in SEEDS:
        rest, test = train_test_split(recent, test_size=0.2, stratify=recent["target"], random_state=seed)
        _, validation = train_test_split(rest, test_size=0.2, stratify=rest["target"], random_state=seed)
        held = set(test.index) | set(validation.index)
        scores = {}
        for cut, decades in CUTS.items():
            pool = df[df["decade"].isin(decades) & ~df.index.isin(held)]
            scores[cut] = accuracy(pool, validation, seed)
        pick = max(scores, key=scores.get)
        pool = df[df["decade"].isin(CUTS[pick]) & ~df.index.isin(set(test.index))]
        test_scores.append(accuracy(pool, test, seed))
        picks.append(pick)
        validation_table.append(scores)
        lines.append(f"  seed {seed}: " + ", ".join(f"{cut} {100 * v:.2f}" for cut, v in scores.items())
                     + f"; pick {pick}, test {100 * test_scores[-1]:.2f}")
    means = pd.DataFrame(validation_table).mean()
    lines += ["", "Mean validation accuracy by cut: " + ", ".join(f"{c} {100 * v:.2f}" for c, v in means.items()),
              f"Picks: {dict(Counter(picks))}",
              f"Test accuracy of the picked cut: {100 * np.mean(test_scores):.2f}, sd {100 * np.std(test_scores, ddof=1):.2f}"]
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
