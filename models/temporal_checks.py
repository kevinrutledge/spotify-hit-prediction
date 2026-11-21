"""Checks the temporal line, the forest trained on the 2000s and scored on the 2010s.

The notebook scores one forest once on the 2010s. This script reproduces its 89.31 and 82.89 first, then asks what
the number rests on: the forest's own seed, the cutoff of 0.5, songs by artists the 2000s already had, and how the
same forest scores held-out 2000s songs, with whole artists held out or not. The in-decade comparisons repeat over
ten seeds, and each seed's forest scores both its 2000s holdout and the 2010s, so the drop is paired within a seed. A song is called a hit only when its score is above the cutoff, since a forest's
predict sends a tie at 0.5 to the first class, the non-hit.

Run from the repo root:
    uv run --no-project --with scikit-learn==1.7.2 --with pandas==2.3.3 python models/temporal_checks.py
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).with_name("temporal_checks.txt")
AUDIO = ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness", "instrumentalness",
         "liveness", "valence", "tempo", "duration_ms", "time_signature", "chorus_hit", "sections"]
ARTIST = ["artist_popularity", "artist_followers"]
SETS = {"audio": AUDIO, "artist only": ARTIST, "all seventeen": AUDIO + ARTIST}
SEEDS = range(10)
T_975_DF9 = 2.262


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


def rates(y, called):
    tp = int(((called == 1) & (y == 1)).sum())
    fp = int(((called == 1) & (y == 0)).sum())
    fn = int(((called == 0) & (y == 1)).sum())
    tn = int(((called == 0) & (y == 0)).sum())
    return {"accuracy": (tp + tn) / len(y), "precision": tp / (tp + fp), "recall": tp / (tp + fn),
            "specificity": tn / (tn + fp), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "called": (tp + fp) / len(y)}


def describe(r):
    return (f"accuracy {100 * r['accuracy']:.2f}, precision {100 * r['precision']:.2f}, recall {100 * r['recall']:.2f}, "
            f"specificity {100 * r['specificity']:.2f}, tp {r['tp']} fp {r['fp']} fn {r['fn']} tn {r['tn']}, "
            f"called hits {100 * r['called']:.1f} percent")


def mean_ci(values):
    values = np.array(values)
    half = T_975_DF9 * values.std(ddof=1) / np.sqrt(len(values))
    return (f"{100 * values.mean():.2f}, sd {100 * values.std(ddof=1):.2f}, 95% CI {100 * (values.mean() - half):.2f} "
            f"to {100 * (values.mean() + half):.2f}")


def main():
    df = load()
    past, future = df[df["decade"] == "00s"], df[df["decade"] == "10s"]
    y = future["target"].to_numpy()
    lines = [f"python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}",
             f"train 2000s {len(past)} songs, test 2010s {len(future)} songs, {int(y.sum())} hits", ""]

    lines.append("Seed 42, the notebook's forests, for parity with FINAL_REPORT.md (89.31, 82.89):")
    models, scores = {}, {}
    for name, features in SETS.items():
        models[name] = forest(42).fit(past[features], past["target"])
        scores[name] = models[name].predict_proba(future[features])[:, 1]
        lines.append(f"  {name:<14} {describe(rates(y, (scores[name] > 0.5).astype(int)))}")
    full, audio = (scores["all seventeen"] > 0.5).astype(int), (scores["audio"] > 0.5).astype(int)
    full_only = int(((full == y) & (audio != y)).sum())
    audio_only = int(((full != y) & (audio == y)).sum())
    lines.append(f"  all seventeen against audio: {full_only} songs only all seventeen gets right, {audio_only} only "
                 f"audio, exact McNemar p {binomtest(min(full_only, audio_only), full_only + audio_only).pvalue:.1e}")

    lines += ["", "Cutoff sweep, all seventeen at seed 42 on the 2010s:"]
    for cutoff in (0.5, 0.6, 0.7):
        lines.append(f"  {cutoff}: {describe(rates(y, (scores["all seventeen"] > cutoff).astype(int)))}")

    lines += ["", "Mean forest score by class on the 2010s, seed 42:"]
    for name in ("audio", "all seventeen"):
        lines.append(f"  {name:<14} non-hits {scores[name][y == 0].mean():.3f}, hits {scores[name][y == 1].mean():.3f}")

    seen_artists = set(past["artist"])
    seen = future["artist"].isin(seen_artists).to_numpy()
    past_label = past.groupby("artist")["target"].first()
    same_label = (future.loc[seen, "target"].to_numpy() == past_label.loc[future.loc[seen, "artist"]].to_numpy())
    lines += ["", (f"2010s rows whose artist string is in the 2000s data: {int(seen.sum())} of {len(future)}, "
                  f"{100 * seen.mean():.1f} percent, {100 * same_label.mean():.1f} percent of them with the same label"),
              (f"  distinct 2010s artists {future['artist'].nunique()}, of them in the 2000s "
              f"{future.loc[seen, 'artist'].nunique()}")]
    for name in ("audio", "all seventeen"):
        called = (scores[name] > 0.5).astype(int)
        lines.append(f"  {name:<14} repeat artists {100 * (called[seen] == y[seen]).mean():.2f}, "
                     f"new artists ({int((~seen).sum())} songs) {100 * (called[~seen] == y[~seen]).mean():.2f}")

    popularity = future["artist_popularity"].to_numpy()
    called = (scores["all seventeen"] > 0.5).astype(int)
    lines += ["", "Share of 2010s non-hits called hits, all seventeen at seed 42, by artist popularity:"]
    for low, high in ((0, 40), (40, 60), (60, 80), (80, 101)):
        band = (y == 0) & (popularity >= low) & (popularity < high)
        lines.append(f"  popularity {low} to {high - 1}: {int(called[band].sum())} of {int(band.sum())}, "
                     f"{100 * called[band].mean():.1f} percent")
    false_alarms = (y == 0) & (called == 1)
    lines.append(f"  false alarms by new artists: {int((false_alarms & ~seen).sum())} of {int(false_alarms.sum())}")

    lines += ["", "Median artist popularity by class and decade:"]
    for decade, part in df.groupby("decade"):
        medians = part.groupby("target")["artist_popularity"].median()
        lines.append(f"  {decade}: non-hits {medians[0]:.0f}, hits {medians[1]:.0f}")

    lines += ["", "Ten forest seeds on the notebook's temporal split:"]
    for name, features in SETS.items():
        values = [(forest(seed).fit(past[features], past["target"]).predict(future[features]) == y).mean()
                  for seed in SEEDS]
        lines.append(f"  {name:<14} {mean_ci(values)}, range {100 * min(values):.2f} to {100 * max(values):.2f}")

    records = []
    for seed in SEEDS:
        holdouts = {
            "random": train_test_split(past.index, test_size=0.2, stratify=past["target"], random_state=seed),
            "by artist": [past.index[i] for i in next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                                                      .split(past, groups=past["artist"]))],
        }
        for holdout, (train_index, test_index) in holdouts.items():
            held = past.loc[test_index]
            for name in ("audio", "all seventeen"):
                features = SETS[name]
                model = forest(seed).fit(past.loc[train_index, features], past.loc[train_index, "target"])
                inside = rates(held["target"].to_numpy(), model.predict(held[features]))
                across = rates(y, model.predict(future[features]))
                in_scores = model.predict_proba(held[features])[:, 1]
                out_scores = model.predict_proba(future[features])[:, 1]
                held_y = held["target"].to_numpy()
                records.append({"holdout": holdout, "model": name, "seed": seed,
                                **{f"in {k}": inside[k] for k in ("accuracy", "recall", "specificity")},
                                **{f"across {k}": across[k] for k in ("accuracy", "recall", "specificity")},
                                "in non-hit score": in_scores[held_y == 0].mean(),
                                "across non-hit score": out_scores[y == 0].mean(),
                                "in hit score": in_scores[held_y == 1].mean(),
                                "across hit score": out_scores[y == 1].mean()})
    table = pd.DataFrame(records)
    lines += ["", ("Ten seeds, a forest trained on 80 percent of the 2000s, scored on its 20 percent 2000s holdout "
                  "and on the 2010s:")]
    for (holdout, name), part in table.groupby(["holdout", "model"], sort=False):
        lines.append(f"  holdout {holdout}, {name}:")
        for metric in ("accuracy", "recall", "specificity"):
            drop = part[f"across {metric}"] - part[f"in {metric}"]
            lines.append(f"    {metric:<11} in decade {100 * part[f'in {metric}'].mean():.2f}, across "
                         f"{100 * part[f'across {metric}'].mean():.2f}, across minus in {mean_ci(drop)}")
        lines.append(f"    mean score, non-hits {part['in non-hit score'].mean():.3f} in decade and "
                     f"{part['across non-hit score'].mean():.3f} across; hits {part['in hit score'].mean():.3f} and "
                     f"{part['across hit score'].mean():.3f}")

    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
