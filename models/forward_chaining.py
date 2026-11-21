"""Tests the audio forest across every decade boundary, not only the 2000s to the 2010s.

The temporal test has one boundary, so its drop has no replicate. The decade files give five: each decade trains a
forest on 80 percent of its songs, which scores the other 20 percent and then the next decade. The artist features were
fetched only for 2000 to 2019, so this runs on the fifteen audio features. Each boundary repeats over ten seeds, and
each seed's forest scores both sets, so each drop is paired within a seed.

Run from the repo root:
    uv run --no-project --with scikit-learn==1.7.2 --with pandas==2.3.3 python models/forward_chaining.py
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).with_name("forward_chaining.txt")
DECADES = ["60s", "70s", "80s", "90s", "00s", "10s"]
AUDIO = ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness", "instrumentalness",
         "liveness", "valence", "tempo", "duration_ms", "time_signature", "chorus_hit", "sections"]
SEEDS = range(10)
T_975_DF9 = 2.262


def main():
    frames = {d: pd.read_csv(ROOT / f"data/dataset-of-{d}.csv") for d in DECADES}
    lines = [f"python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}",
             "Audio forest, 200 trees at depth 25, trained on 80 percent of one decade, ten seeds:", ""]
    for past, future in itertools.pairwise(DECADES):
        inside, across = [], []
        for seed in SEEDS:
            train, held = train_test_split(frames[past], test_size=0.2, stratify=frames[past]["target"],
                                           random_state=seed)
            model = RandomForestClassifier(n_estimators=200, max_depth=25, random_state=seed, n_jobs=-1)
            model.fit(train[AUDIO], train["target"])
            inside.append((model.predict(held[AUDIO]) == held["target"]).mean())
            across.append((model.predict(frames[future][AUDIO]) == frames[future]["target"]).mean())
        drop = np.array(inside) - np.array(across)
        half = T_975_DF9 * drop.std(ddof=1) / np.sqrt(len(drop))
        lines.append(f"  {past} to {future}: in decade {100 * np.mean(inside):.2f}, next decade "
                     f"{100 * np.mean(across):.2f}, drop {100 * drop.mean():.2f}, 95% CI "
                     f"{100 * (drop.mean() - half):.2f} to {100 * (drop.mean() + half):.2f}")
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
