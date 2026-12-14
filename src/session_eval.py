"""Cross-session evaluation: does MORE DATA (more recording sessions) let the MLP beat OLS?

Run from the project root, on recordings that have raw landmarks (format_version 2), e.g.

    python -m src.session_eval --name ETHAN --files ETHAN_0.npz ETHAN_2.npz ETHAN_3.npz --features v2 \\
                               --mlp-fusion output

For every session used as the TEST session (all its frames, all 25 positions), both models are trained on
the frames of k OTHER sessions, for k = 1 .. n-1 (every combination of k training sessions), and scored on the
test session. This measures what matters in practice: a model calibrated in earlier sessions applied to a new
one. Both models are fitted on exactly the same frames (the MLP's early stopping holds some training POSITIONS
out of the weight updates; OLS is fitted without them too, as in `model_eval`) and the MLP is repeated with
several seeds.

The key numbers are how each model changes when k grows (paired over the test sessions) and whether the gap
MLP - OLS shrinks or reverses.

Outputs (results/model_eval/): session_eval_<NAME><tag>.csv / _summary.txt / .png
"""

import argparse
import csv
import itertools
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from src.regression import OLS
from src.NeuralNetwork import MLPRegressor
from src.training import (
    find_files, load_recordings, compute_metrics, stimulus_level_error,
    OLS_DEGREE, W_DECAY, W_DECAY_VALUE, FEATURE_SETS,
)

RESULTS_DIR = "results/model_eval"
METRICS = ("mean_2d_px", "stim_2d_px", "rmse_x_px", "rmse_y_px", "r2_x", "r2_y")
LABELS = {"mean_2d_px": "mean 2D px", "stim_2d_px": "stim 2D px", "rmse_x_px": "X RMSE px",
          "rmse_y_px": "Y RMSE px", "r2_x": "R2 x", "r2_y": "R2 y"}
HIGHER_IS_BETTER = ("r2_x", "r2_y")


def score(model, features, targets, file_idxs, point_idxs):
    pred = model.predict(features)
    m = compute_metrics(pred, targets)
    return {"mean_2d_px": m["mean_2d_px"], "stim_2d_px": stimulus_level_error(pred, targets, file_idxs, point_idxs),
            "rmse_x_px": m["rmse_x_px"], "rmse_y_px": m["rmse_y_px"], "r2_x": m["r2_x"], "r2_y": m["r2_y"]}


def ci_text(values):
    """mean and 95% CI (t) over the test sessions."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return f"{values.mean():+.3f}"
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return f"{values.mean():+.3f} [{values.mean() - half:+.3f}, {values.mean() + half:+.3f}]"


def run(features, targets, file_idxs, point_idxs, names, seeds, model_kwargs, max_subsets=None, subset_seed=0):
    """(test session, training sessions) configurations -> list of record dicts.

    For every test session and every k, all combinations of k training sessions are used, or at most
    `max_subsets` randomly chosen ones (same choice for every model setting) to bound the run time.
    """
    records = []
    rng = np.random.default_rng(subset_seed)
    n_sessions = len(names)
    for test_session in range(n_sessions):
        others = [s for s in range(n_sessions) if s != test_session]
        test = file_idxs == test_session
        for k in range(1, len(others) + 1):
            combos = list(itertools.combinations(others, k))
            if max_subsets and len(combos) > max_subsets:
                combos = [combos[i] for i in sorted(rng.choice(len(combos), max_subsets, replace=False))]
            for train_sessions in combos:
                train = np.isin(file_idxs, train_sessions)
                label = "+".join(names[s] for s in train_sessions)
                print(f"  test {names[test_session]}  <-  train on {label}", flush=True)
                fit_rows = ols_scores = None
                for seed in seeds:
                    mlp = MLPRegressor(seed=seed, **model_kwargs).fit(
                        features[train], targets[train], groups=point_idxs[train])
                    mlp_fit_rows = np.flatnonzero(train)[mlp.train_idxs]
                    if fit_rows is None:
                        # OLS gets exactly the frames the MLP is fitted on (its early-stopping positions left out).
                        fit_rows = mlp_fit_rows
                        ols = OLS(degree=OLS_DEGREE).fit(features[fit_rows], targets[fit_rows])
                        ols_scores = score(ols, features[test], targets[test], file_idxs[test], point_idxs[test])
                    elif not np.array_equal(mlp_fit_rows, fit_rows):
                        raise RuntimeError("The training frames changed between seeds; the comparison would be unfair.")
                    records.append({"k": k, "test": names[test_session], "train": label, "model": "MLP", "seed": seed,
                                    **score(mlp, features[test], targets[test], file_idxs[test], point_idxs[test])})
                records.append({"k": k, "test": names[test_session], "train": label, "model": "OLS", "seed": "",
                                **ols_scores})
    return records


def per_test_session(records, ks, names):
    """{k: {model: {metric: array over test sessions}}}: MLP averaged over seeds and training subsets."""
    table = {}
    for k in ks:
        table[k] = {"OLS": {m: [] for m in METRICS}, "MLP": {m: [] for m in METRICS}}
        for test_name in names:
            for model in ("OLS", "MLP"):
                rows = [r for r in records if r["k"] == k and r["test"] == test_name and r["model"] == model]
                if not rows:
                    continue
                for metric in METRICS:
                    table[k][model][metric].append(np.mean([r[metric] for r in rows]))
        for model in table[k]:
            for metric in METRICS:
                table[k][model][metric] = np.array(table[k][model][metric])
    return table


def build_summary(label, settings, table, ks, names):
    lines = [f"Cross-session evaluation - {label}", ""] + [f"{key}: {value}" for key, value in settings.items()] + [""]
    lines.append("Per k (number of training sessions), mean over the test sessions; MLP averaged over seeds and subsets.")
    lines.append(f"{'k':>2}  {'metric':>11}  {'OLS':>9}  {'MLP':>9}  {'MLP - OLS (95% CI over test sessions)':>42}  MLP better in")
    for k in ks:
        for metric in METRICS:
            ols, mlp = table[k]["OLS"][metric], table[k]["MLP"][metric]
            diff = mlp - ols
            better = (diff > 0) if metric in HIGHER_IS_BETTER else (diff < 0)
            lines.append(f"{k:>2}  {LABELS[metric]:>11}  {ols.mean():>9.3f}  {mlp.mean():>9.3f}  {ci_text(diff):>42}  "
                         f"{int(better.sum())}/{len(diff)} test sessions")
        lines.append("")

    if len(ks) > 1:
        k_first, k_last = ks[0], ks[-1]
        lines.append(f"Effect of more data: k = {k_first} -> {k_last} training sessions, paired over the test sessions")
        lines.append("(negative error change = better)")
        lines.append(f"{'metric':>11}  {'OLS change':>34}  {'MLP change':>34}  {'gap change (MLP-OLS)':>34}")
        for metric in METRICS:
            change = {m: table[k_last][m][metric] - table[k_first][m][metric] for m in ("OLS", "MLP")}
            gap_change = change["MLP"] - change["OLS"]
            lines.append(f"{LABELS[metric]:>11}  {ci_text(change['OLS']):>34}  {ci_text(change['MLP']):>34}  {ci_text(gap_change):>34}")
        lines.append("")
    lines += ["Reading: 'gap change' < 0 on an error metric means the MLP gains more from the extra sessions than OLS",
              "does. With few test sessions the CIs are wide; a CI that includes 0 means no clear difference.",
              f"Test sessions: {names}."]
    return "\n".join(lines)


def save_csv(path, records):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["k", "test_session", "train_sessions", "model", "seed", *METRICS])
        for r in records:
            writer.writerow([r["k"], r["test"], r["train"], r["model"], r["seed"], *[f"{r[m]:.6f}" for m in METRICS]])


def plot(table, ks, names, save_path, title):
    mlp_colour, ols_colour = "#2a78d6", "#eb6834"
    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    metrics = ("mean_2d_px", "rmse_y_px", "rmse_x_px", "r2_y")
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.0 * len(metrics), 4.4), facecolor=surface)
    for ax, metric in zip(axes, metrics):
        ax.set_facecolor(surface)
        for model, colour, style in (("OLS", ols_colour, "--"), ("MLP", mlp_colour, "-")):
            per_session = np.array([table[k][model][metric] for k in ks])   # (k, test sessions)
            ax.plot(ks, per_session.mean(axis=1), color=colour, lw=2.4, ls=style, marker="o", ms=6, label=model)
            for column in per_session.T:
                ax.plot(ks, column, color=colour, lw=0.8, alpha=0.35)
        ax.set_xticks(ks)
        ax.set_xlabel("Training sessions (k)", color=muted)
        ax.set_title(LABELS[metric], color=ink, fontsize=12, loc="left")
        ax.grid(True, axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=muted)
    axes[0].legend(frameon=False, labelcolor=ink)
    fig.suptitle(title, color=ink, fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.01, f"Thick = mean over test sessions {names}; thin = each test session. Test = a session not used in training.",
             fontsize=8.5, color=muted)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Cross-session OLS vs MLP evaluation (more sessions = more data).")
    parser.add_argument("--name", default="ETHAN")
    parser.add_argument("--files", nargs="+", default=None, help="the sessions to use, e.g. ETHAN_0.npz ETHAN_2.npz ETHAN_3.npz")
    parser.add_argument("--features", default="v2", choices=["stored", *FEATURE_SETS])
    parser.add_argument("--n-seeds", type=int, default=3, help="MLP seeds per configuration (default 3)")
    parser.add_argument("--mlp-seed", type=int, default=0)
    parser.add_argument("--mlp-fusion", default="output", choices=["input", "output"])
    parser.add_argument("--mlp-x-pose", default="all", choices=list(MLPRegressor.POSE_CHOICES),
                        help="head-pose inputs of the MLP's X network (all, yaw, pitch, none)")
    parser.add_argument("--mlp-y-pose", default="all", choices=list(MLPRegressor.POSE_CHOICES))
    parser.add_argument("--max-subsets", type=int, default=None,
                        help="at most this many training-session combinations per (test session, k); default all")
    parser.add_argument("--mlp-skip", action="store_true", help="add the direct linear input->output path")
    parser.add_argument("--w-decay", action="store_true")
    parser.add_argument("--w-decay-value", type=float, default=W_DECAY_VALUE)
    args = parser.parse_args()

    label, paths = find_files(args.name, only_files=args.files)
    if len(paths) < 2:
        raise SystemExit("At least two sessions are needed (one to train on, one to test on).")
    names = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    features, point_idxs, file_idxs, targets = load_recordings(paths, args.features)
    print(f"Loaded {len(features)} frames from {names} (feature set {args.features})")

    weight_decay = args.w_decay_value if (W_DECAY or args.w_decay) else 0.0
    model_kwargs = dict(weight_decay=weight_decay, fusion=args.mlp_fusion,
                        pose_x=MLPRegressor.POSE_CHOICES[args.mlp_x_pose],
                        pose_y=MLPRegressor.POSE_CHOICES[args.mlp_y_pose], linear_skip=args.mlp_skip)
    seeds = [args.mlp_seed + k for k in range(max(1, args.n_seeds))]

    records = run(features, targets, file_idxs, point_idxs, names, seeds, model_kwargs, args.max_subsets)
    ks = sorted({r["k"] for r in records})
    table = per_test_session(records, ks, names)

    tag = (f"_wd{weight_decay:g}" if weight_decay > 0 else "") + (f"_f{args.features}" if args.features != "stored" else "") + (
        "_fo" if args.mlp_fusion == "output" else "") + (f"_xp{args.mlp_x_pose}" if args.mlp_x_pose != "all" else "") + (
        f"_yp{args.mlp_y_pose}" if args.mlp_y_pose != "all" else "") + (
        "_sk" if args.mlp_skip else "")
    settings = {"sessions": names, "feature set": args.features, "MLP eye fusion": args.mlp_fusion,
                "MLP X-network head pose": args.mlp_x_pose, "MLP Y-network head pose": args.mlp_y_pose,
                "max training-session subsets per (test, k)": args.max_subsets or "all",
                "MLP linear skip": args.mlp_skip,
                "MLP weight decay": weight_decay if weight_decay > 0 else "off", "MLP seeds": seeds,
                "OLS degree": OLS_DEGREE}
    summary = build_summary(label, settings, table, ks, names)
    print("\n" + summary)

    base = os.path.join(RESULTS_DIR, f"session_eval_{label}{tag}")
    save_csv(base + ".csv", records)
    with open(base + "_summary.txt", "w", encoding="utf-8") as file:
        file.write(summary + "\n")
    plot(table, ks, names, base + ".png", f"OLS vs MLP with more training sessions - {label}")
    print(f"\nSaved results to {base}.*")


if __name__ == "__main__":
    main()
