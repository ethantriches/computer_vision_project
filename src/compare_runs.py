"""Paired comparison of two multi-split result files from `src.model_eval`.

Typical use: does adding the only-Y supplement change the scores?

    python -m src.compare_runs results/model_eval/seed_split_test_ETHAN.csv \\
                               results/model_eval/seed_split_test_ETHAN_ysup.csv

For each model (OLS, MLP) and metric, the test score of every split (MLP: averaged over its
seeds, as in Adam's law) of run B is compared with the same split of run A. The splits must have
the same test stimuli, otherwise the comparison is refused. The difference B - A is reported with
a 95% confidence interval over the splits and the number of splits where B is better.
The report is also saved to results/model_eval/compare_<A>_vs_<B>.txt.
"""

import csv
import os
import sys

import numpy as np
from scipy import stats

RESULTS_DIR = "results/model_eval"
METRICS = ("r2_x", "r2_y", "mean_2d_px", "stim_2d_px")
METRIC_LABELS = {"r2_x": "R2 x", "r2_y": "R2 y", "mean_2d_px": "mean 2D px", "stim_2d_px": "stim 2D px"}


def load_split_scores(path):
    """{split_seed: test_points}, {model: {split_seed: {metric: score}}} (MLP averaged over seeds)."""
    points, raw = {}, {}
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            if row["set"] != "test":
                continue
            split = int(row["split_seed"])
            points[split] = row["test_points"]
            raw.setdefault(row["model"], {}).setdefault(split, []).append([float(row[m]) for m in METRICS])
    scores = {model: {split: dict(zip(METRICS, np.mean(rows, axis=0))) for split, rows in by_split.items()}
              for model, by_split in raw.items()}
    return points, scores


def compare(path_a, path_b):
    points_a, scores_a = load_split_scores(path_a)
    points_b, scores_b = load_split_scores(path_b)
    splits = sorted(set(points_a) & set(points_b))
    if not splits:
        raise SystemExit("The two files have no split in common.")
    different = [s for s in splits if points_a[s] != points_b[s]]
    if different:
        raise SystemExit(f"Different test stimuli in splits {different}: the runs are not comparable.")

    name_a, name_b = (os.path.splitext(os.path.basename(p))[0] for p in (path_a, path_b))
    lines = [f"Paired comparison, B - A over {len(splits)} split(s) (same test stimuli in every split)",
             f"A: {name_a}", f"B: {name_b}", "",
             f"{'model':>5}  {'metric':>11}  {'A':>9}  {'B':>9}  {'B - A':>8}  {'95% CI':>20}  B better in"]
    for model in ("OLS", "MLP"):
        for metric in METRICS:
            a = np.array([scores_a[model][s][metric] for s in splits])
            b = np.array([scores_b[model][s][metric] for s in splits])
            diffs = b - a
            better = (diffs > 0) if metric.startswith("r2") else (diffs < 0)
            if len(splits) > 1:
                half = stats.t.ppf(0.975, len(splits) - 1) * diffs.std(ddof=1) / np.sqrt(len(splits))
                interval = f"[{diffs.mean() - half:+.3f}, {diffs.mean() + half:+.3f}]"
            else:
                interval = "n/a"
            lines.append(f"{model:>5}  {METRIC_LABELS[metric]:>11}  {a.mean():>9.3f}  {b.mean():>9.3f}  "
                         f"{diffs.mean():>+8.3f}  {interval:>20}  {int(better.sum())}/{len(splits)} splits")
    lines += ["", "Positive R2 difference or negative error difference means B is better. A CI that includes 0",
              "means no clear change. The unit is the split, so the CI is wide with few splits."]
    report = "\n".join(lines)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"compare_{name_a}_vs_{name_b}.txt")
    with open(out_path, "w", encoding="utf-8") as file:
        file.write(report + "\n")
    print(report + f"\n\nSaved to {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    compare(sys.argv[1], sys.argv[2])
