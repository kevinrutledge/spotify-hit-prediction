"""Gives XGBoost the forest's tuning budget, so the boosting comparison is not one untuned run against a search.

The notebook ran XGBoost once, 200 trees at depth 6 and the default learning rate of 0.3, while the forest got a
20-draw randomized search with five-fold cross-validation. Here XGBoost gets the same 20 draws and five folds on the
training songs of each of ten seeds, over the learning rate, tree count, depth, row and column subsampling, and the
minimum child weight, and the winner is scored once on that seed's test songs beside the hand-set forest. Only the
training songs choose the settings.

XGBoost links OpenMP at runtime, and scikit-learn's wheel ships one, so the run points the loader at it. From the
repo root:
    uv run --no-project --with scikit-learn==1.7.2 --with pandas==2.3.3 --with xgboost==3.1.1 bash -c \
      'DYLD_LIBRARY_PATH=$(python -c "import os, sklearn; print(os.path.dirname(sklearn.__file__) + \"/.dylibs\")") \
       python models/xgboost_tuning.py'
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).with_name("xgboost_tuning.txt")
AUDIO = ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness", "instrumentalness",
         "liveness", "valence", "tempo", "duration_ms", "time_signature", "chorus_hit", "sections"]
GRID = {"learning_rate": [0.02, 0.05, 0.1, 0.3], "n_estimators": [200, 400, 800, 1200],
        "max_depth": [3, 4, 5, 6, 8], "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 5, 10]}
SEEDS = range(10)
T_975_DF9 = 2.262
TEST_OVER_TRAIN = 2454 / 9816


def intervals(differences):
    d = np.array(differences)
    mean, sd = d.mean(), d.std(ddof=1)
    plain = T_975_DF9 * sd / np.sqrt(len(d))
    corrected = T_975_DF9 * sd * np.sqrt(1 / len(d) + TEST_OVER_TRAIN)
    return (f"{100 * mean:+.2f} points, sd {100 * sd:.2f}, wins {int((d > 0).sum())} of {len(d)}, t CI "
            f"{100 * (mean - plain):+.2f} to {100 * (mean + plain):+.2f}, Nadeau-Bengio CI "
            f"{100 * (mean - corrected):+.2f} to {100 * (mean + corrected):+.2f}")


def main():
    df = pd.concat([pd.read_csv(ROOT / f"data/dataset-of-{d}.csv") for d in ["00s", "10s"]], ignore_index=True)
    lines = [(f"python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}, "
             f"xgboost {xgboost.__version__}"), f"grid {GRID}", ""]
    rows = []
    for seed in SEEDS:
        train, test = train_test_split(df, test_size=0.2, stratify=df["target"], random_state=seed)
        y = test["target"].to_numpy()
        search = RandomizedSearchCV(XGBClassifier(random_state=seed, eval_metric="logloss", n_jobs=1), GRID,
                                    n_iter=20, cv=5, random_state=seed, n_jobs=-1)
        search.fit(train[AUDIO], train["target"])
        forest = RandomForestClassifier(n_estimators=200, max_depth=25, random_state=seed, n_jobs=-1)
        forest.fit(train[AUDIO], train["target"])
        rows.append({"hand-set forest": (forest.predict(test[AUDIO]) == y).mean(),
                     "tuned xgboost": (search.predict(test[AUDIO]) == y).mean(),
                     "tuned xgboost, cross-validated": search.best_score_})
        lines.append(f"  seed {seed}: picked {search.best_params_}, cross-validated {100 * search.best_score_:.2f}")
    table = pd.DataFrame(rows)
    lines += ["", "Ten seeds, each its own 20 percent split of 2000-2019, mean and sd:"]
    for column in table.columns:
        lines.append(f"  {column:<32} {100 * table[column].mean():.2f}  sd {100 * table[column].std(ddof=1):.2f}")
    lines += ["", (f"Tuned XGBoost minus the hand-set forest, paired: "
                  f"{intervals(table['tuned xgboost'] - table['hand-set forest'])}")]
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
