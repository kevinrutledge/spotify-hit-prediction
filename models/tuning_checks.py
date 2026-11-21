"""Tests the null result on the tuning line, the tuned forest and XGBoost against the hand-set forest.

The notebook scores each model once, on the seed-42 split of 2000 to 2019, so a 0.16-point gap between the tuned and
the hand-set forest is four songs. This script reproduces the notebook's three numbers first, then pairs the models
on the same test songs with an exact McNemar test, and repeats every comparison over ten seeds, each drawing its own
split. The search reruns inside each seed, so the ten seeds test the search and not only the configuration it picked
at seed 42. Each paired difference gets a plain t interval and the Nadeau and Bengio corrected one, since the ten
training sets overlap.

XGBoost links OpenMP at runtime, and scikit-learn's wheel ships one, so the run points the loader at it. From the
repo root:
    uv run --no-project --with scikit-learn==1.7.2 --with pandas==2.3.3 --with xgboost==3.1.1 bash -c \
      'DYLD_LIBRARY_PATH=$(python -c "import os, sklearn; print(os.path.dirname(sklearn.__file__) + \"/.dylibs\")") \
       python models/tuning_checks.py'
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).with_name("tuning_checks.txt")
AUDIO = ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness", "instrumentalness",
         "liveness", "valence", "tempo", "duration_ms", "time_signature", "chorus_hit", "sections"]
GRID = {"n_estimators": [100, 150, 200, 250, 300, 400], "max_depth": [15, 20, 25, 30, 35],
        "min_samples_split": [2, 5, 10, 15], "min_samples_leaf": [1, 2, 4]}
SEEDS = range(10)
T_975_DF9 = 2.262
TEST_OVER_TRAIN = 2454 / 9816


def load():
    return pd.concat([pd.read_csv(ROOT / f"data/dataset-of-{d}.csv") for d in ["00s", "10s"]], ignore_index=True)


def hand_set(seed):
    return RandomForestClassifier(n_estimators=200, max_depth=25, random_state=seed, n_jobs=-1)


def search(seed):
    return RandomizedSearchCV(RandomForestClassifier(random_state=seed), GRID, n_iter=20, cv=5, random_state=seed,
                              n_jobs=-1)


def booster(seed):
    return XGBClassifier(n_estimators=200, max_depth=6, random_state=seed, eval_metric="logloss")


def mcnemar(y, first, second):
    first_only = int(((first == y) & (second != y)).sum())
    second_only = int(((first != y) & (second == y)).sum())
    return first_only, second_only, binomtest(min(first_only, second_only), first_only + second_only).pvalue


def intervals(differences):
    d = np.array(differences)
    mean, sd = d.mean(), d.std(ddof=1)
    plain = T_975_DF9 * sd / np.sqrt(len(d))
    corrected = T_975_DF9 * sd * np.sqrt(1 / len(d) + TEST_OVER_TRAIN)
    return (f"{100 * mean:+.2f} points, sd {100 * sd:.2f}, wins {int((d > 0).sum())} of {len(d)}, ties "
            f"{int((d == 0).sum())}, t CI {100 * (mean - plain):+.2f} to {100 * (mean + plain):+.2f}, "
            f"Nadeau-Bengio CI {100 * (mean - corrected):+.2f} to {100 * (mean + corrected):+.2f}")


def main():
    df = load()
    lines = [(f"python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}, "
             f"xgboost {xgboost.__version__}"), ""]

    train, test = train_test_split(df, test_size=0.2, stratify=df["target"], random_state=42)
    y = test["target"].to_numpy()
    hand = hand_set(42).fit(train[AUDIO], train["target"])
    tuned = search(42).fit(train[AUDIO], train["target"])
    xgb = booster(42).fit(train[AUDIO], train["target"])
    default = RandomForestClassifier(random_state=42, n_jobs=-1).fit(train[AUDIO], train["target"])
    predictions = {"hand-set": hand.predict(test[AUDIO]), "tuned": tuned.predict(test[AUDIO]),
                   "xgboost": xgb.predict(test[AUDIO]), "library default": default.predict(test[AUDIO])}
    lines.append("Seed 42, the notebook's split, for parity with FINAL_REPORT.md (85.37, 85.21, 85.04):")
    for name, p in predictions.items():
        lines.append(f"  {name:<16} accuracy {100 * (p == y).mean():.2f}, precision {100 * precision_score(y, p):.2f}, "
                     f"recall {100 * recall_score(y, p):.2f}, called hits {100 * p.mean():.1f} percent")
    lines.append(f"  search best {tuned.best_params_}, cross-validated {100 * tuned.best_score_:.2f}")
    for name in ("tuned", "xgboost", "library default"):
        first_only, second_only, p = mcnemar(y, predictions["hand-set"], predictions[name])
        lines.append(f"  hand-set against {name}: {first_only} songs only the hand-set gets right, {second_only} only "
                     f"the {name}, exact McNemar p {p:.3f}")

    hand_depths = [tree.get_depth() for tree in hand.estimators_]
    default_depths = [tree.get_depth() for tree in default.estimators_]
    lines += ["", "Tree depths and training accuracy at seed 42:",
              (f"  hand-set: depth min {min(hand_depths)}, median {np.median(hand_depths):.0f}, max {max(hand_depths)}; "
              f"training accuracy {100 * (hand.predict(train[AUDIO]) == train['target']).mean():.2f}"),
              (f"  library default, no depth cap: median depth {np.median(default_depths):.0f}, "
              f"range {min(default_depths)} to {max(default_depths)}"), ""]

    rows = []
    for seed in SEEDS:
        train, test = train_test_split(df, test_size=0.2, stratify=df["target"], random_state=seed)
        y = test["target"].to_numpy()
        seed_search = search(seed).fit(train[AUDIO], train["target"])
        fixed = RandomForestClassifier(n_estimators=200, max_depth=30, min_samples_split=5, random_state=seed,
                                       n_jobs=-1)
        rows.append({
            "hand-set": (hand_set(seed).fit(train[AUDIO], train["target"]).predict(test[AUDIO]) == y).mean(),
            "seed-42 tuned settings": (fixed.fit(train[AUDIO], train["target"]).predict(test[AUDIO]) == y).mean(),
            "search rerun in the seed": (seed_search.predict(test[AUDIO]) == y).mean(),
            "xgboost": (booster(seed).fit(train[AUDIO], train["target"]).predict(test[AUDIO]) == y).mean(),
        })
        lines.append(f"  seed {seed}: search picked {seed_search.best_params_}")
    table = pd.DataFrame(rows)
    lines += ["", "Ten seeds, each its own 20 percent split of 2000-2019, mean and sd:"]
    for column in table.columns:
        lines.append(f"  {column:<26} {100 * table[column].mean():.2f}  sd {100 * table[column].std(ddof=1):.2f}")
    lines += ["", "Paired differences against the hand-set forest, each seed on its own test set:"]
    for column in ("seed-42 tuned settings", "search rerun in the seed", "xgboost"):
        lines.append(f"  {column:<26} {intervals(table[column] - table['hand-set'])}")

    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
