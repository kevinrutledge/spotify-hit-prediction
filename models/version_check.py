"""Scores the three stage-two forests at seed 42 under whichever scikit-learn runs it.

The same code, data, and seed gave 85.37 for the hand-set forest in the notebook and 85.04 under a newer release, so
this script is run once per release and writes one file per release, to show the version alone moves the score.

Run from the repo root, once for each release:
    uv run --no-project --with scikit-learn==1.7.2 --with pandas==2.3.3 python models/version_check.py
    uv run --no-project --with scikit-learn==1.9.1 --with pandas==2.3.3 python models/version_check.py
"""

import sys
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).with_name(f"version_check_{sklearn.__version__}.txt")
AUDIO = ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness", "instrumentalness",
         "liveness", "valence", "tempo", "duration_ms", "time_signature", "chorus_hit", "sections"]
FORESTS = {
    "hand-set, 200 trees at depth 25": {"n_estimators": 200, "max_depth": 25},
    "the search's pick, 200 trees at depth 30, min split 5": {"n_estimators": 200, "max_depth": 30,
                                                              "min_samples_split": 5},
    "library default": {},
}


def main():
    df = pd.concat([pd.read_csv(ROOT / f"data/dataset-of-{d}.csv") for d in ["00s", "10s"]], ignore_index=True)
    train, test = train_test_split(df, test_size=0.2, stratify=df["target"], random_state=42)
    lines = [f"python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}",
             "Seed 42, the notebook's 2,454 stage-two test songs, audio features:"]
    for name, settings in FORESTS.items():
        model = RandomForestClassifier(random_state=42, n_jobs=-1, **settings).fit(train[AUDIO], train["target"])
        lines.append(f"  {name:<54} {100 * (model.predict(test[AUDIO]) == test['target']).mean():.2f}")
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
