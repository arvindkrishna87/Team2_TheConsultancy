#!/usr/bin/env python3
"""
Analysts, choice 1: does ensembling the four inner models change the predictions?

Reads outer_<A-E>/ensemble_predictions.csv written by nested_cv.py and compares,
for the same test cases:
  * the refit model (baseline, 512-length embedding),
  * the ensemble (average of the four inner models' probabilities),
  * majority vote of the four members (ties broken by the average),
  * each of the four members, fold by fold.

Outputs (in --out_dir, default <runs_dir>/ensemble_analysis):
  pooled_metrics.csv     accuracy and recalls pooled over the five folds, the
                         range across folds, Brier score, log loss, confidence
  fold_metrics.csv       every model in every fold, members included
  changed_cases.csv      cases whose predicted class differs, refit vs ensemble
  mcnemar.txt            paired exact test, refit vs ensemble
  refit_vs_ensemble.png  each case's refit probability against its ensemble one
  members_per_case.png   the four members, their average and the refit, per case
  fold_accuracy.png      accuracy per fold: members, refit, ensemble
"""

import argparse
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FOLDS = ("A", "B", "C", "D", "E")
BENIGN_COLOR = "#257de0"     # categorical slot 1
HIGH_COLOR = "#f47230"       # categorical slot 2
MEMBER_COLOR = "#9c9c9c"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
LABEL_NAME = {0: "benign", 1: "high-grade"}


def load(runs_dir: str) -> pd.DataFrame:
    frames = []
    for fold in FOLDS:
        path = os.path.join(runs_dir, f"outer_{fold}", "ensemble_predictions.csv")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} is missing: has outer fold {fold} finished?")
        frame = pd.read_csv(path)
        frame.insert(0, "outer_fold", fold)
        # Members are named by their validation group, which differs per fold;
        # also number them 1-4 in that order so folds line up.
        names = sorted(c[len("prob_high_member_"):] for c in frame.columns if c.startswith("prob_high_member_"))
        for i, name in enumerate(names, start=1):
            frame[f"prob_m{i}"] = frame[f"prob_high_member_{name}"]
            frame[f"pred_m{i}"] = frame[f"pred_member_{name}"]
            frame[f"m{i}_val_group"] = name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def metrics(y, pred, prob=None) -> dict:
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    out = {
        "n": int(len(y)),
        "accuracy": float(np.mean(pred == y)),
        "benign_recall": float(np.mean(pred[y == 0] == 0)) if np.any(y == 0) else float("nan"),
        "high_grade_recall": float(np.mean(pred[y == 1] == 1)) if np.any(y == 1) else float("nan"),
        "errors": int(np.sum(pred != y)),
    }
    if prob is not None:
        p = np.clip(np.asarray(prob, dtype=float), 1e-7, 1 - 1e-7)
        out["brier"] = float(np.mean((p - y) ** 2))
        out["log_loss"] = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        # Confidence: probability of the predicted class (0.5 = unsure, 1 = certain).
        out["mean_confidence"] = float(np.mean(np.maximum(p, 1 - p)))
        out["mean_conf_correct"] = float(np.mean(np.maximum(p, 1 - p)[pred == y])) if np.any(pred == y) else float("nan")
        out["mean_conf_wrong"] = float(np.mean(np.maximum(p, 1 - p)[pred != y])) if np.any(pred != y) else float("nan")
    return out


MODELS = [("refit", "pred_refit", "prob_high_refit"),
          ("ensemble", "pred_ensemble", "prob_high_ensemble"),
          ("vote", "pred_vote", None)]
MEMBERS = [(f"member_{i}", f"pred_m{i}", f"prob_m{i}") for i in range(1, 5)]


def fold_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fold, part in df.groupby("outer_fold"):
        for name, pred, prob in MODELS + MEMBERS:
            row = {"outer_fold": fold, "model": name}
            if name.startswith("member_"):
                row["val_group"] = part[f"m{name[-1]}_val_group"].iloc[0]
            row.update(metrics(part["true_label"], part[pred], part[prob] if prob else None))
            rows.append(row)
    return pd.DataFrame(rows)


def pooled_table(df: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, pred, prob in MODELS + MEMBERS:
        row = {"model": name}
        row.update(metrics(df["true_label"], df[pred], df[prob] if prob else None))
        per_fold = folds[folds["model"] == name]
        for key in ("accuracy", "benign_recall", "high_grade_recall"):
            row[f"{key}_min"] = float(per_fold[key].min())
            row[f"{key}_max"] = float(per_fold[key].max())
        rows.append(row)
    table = pd.DataFrame(rows)
    table.loc[table["model"].str.startswith("member_"), "model"] = (
        table["model"] + " (pooled over folds; a different model in each fold)"
    )
    return table


def changed_cases(df: pd.DataFrame) -> pd.DataFrame:
    changed = df[df["pred_refit"] != df["pred_ensemble"]].copy()
    changed["direction"] = [
        f"{LABEL_NAME[a]} -> {LABEL_NAME[b]}" for a, b in zip(changed["pred_refit"], changed["pred_ensemble"])
    ]
    changed["true"] = changed["true_label"].map(LABEL_NAME)
    changed["effect"] = np.where(changed["pred_ensemble"] == changed["true_label"], "fixed by ensemble",
                                 "broken by ensemble")
    member_cols = [f"prob_m{i}" for i in range(1, 5)]
    changed["members_above_0.5"] = (changed[member_cols] > 0.5).sum(axis=1)
    cols = ["outer_fold", "case_id", "true", "direction", "effect", "prob_high_refit",
            "prob_high_ensemble", *member_cols, "members_above_0.5"]
    return changed[cols].sort_values(["outer_fold", "case_id"])


def mcnemar(df: pd.DataFrame) -> str:
    refit_ok = df["pred_refit"] == df["true_label"]
    ens_ok = df["pred_ensemble"] == df["true_label"]
    b = int(np.sum(refit_ok & ~ens_ok))   # refit right, ensemble wrong
    c = int(np.sum(~refit_ok & ens_ok))   # ensemble right, refit wrong
    n = b + c
    if n == 0:
        p = 1.0
    else:
        k = min(b, c)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return (
        "Exact McNemar test, refit vs ensemble (same 99 cases)\n"
        f"  refit right, ensemble wrong: {b}\n"
        f"  ensemble right, refit wrong: {c}\n"
        f"  two-sided p = {p:.4f}\n"
        "Only the discordant cases carry information; with few of them the test has\n"
        "little power, so a large p means 'no evidence of a difference', not 'equal'.\n"
    )


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.yaxis.label.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_refit_vs_ensemble(df: pd.DataFrame, path: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.axhline(0.5, color=TEXT_2, linewidth=0.8, linestyle="--")
    ax.axvline(0.5, color=TEXT_2, linewidth=0.8, linestyle="--")
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=1.2, zorder=1)
    for label, color in ((0, BENIGN_COLOR), (1, HIGH_COLOR)):
        part = df[df["true_label"] == label]
        ax.scatter(part["prob_high_refit"], part["prob_high_ensemble"], s=46, color=color,
                   edgecolor="white", linewidth=1.5, label=f"true {LABEL_NAME[label]} (n={len(part)})", zorder=3)
    changed = df[df["pred_refit"] != df["pred_ensemble"]]
    for _, r in changed.iterrows():
        ax.annotate(f"{int(r['case_id'])}", (r["prob_high_refit"], r["prob_high_ensemble"]),
                    xytext=(5, 4), textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("refit: probability of high-grade")
    ax.set_ylabel("ensemble of 4 inner models: probability of high-grade")
    ax.set_title("Refit vs ensemble, every test case (labelled: predicted class changed)",
                 fontsize=10, color=TEXT, loc="left")
    ax.text(0.02, 0.97, "off-diagonal quadrants\n= class changed", transform=ax.transAxes,
            fontsize=8, color=TEXT_2, va="top")
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_members_per_case(df: pd.DataFrame, path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True,
                             gridspec_kw={"width_ratios": [max(1, (df.true_label == 0).sum()),
                                                           max(1, (df.true_label == 1).sum())]})
    member_cols = [f"prob_m{i}" for i in range(1, 5)]
    for ax, label, color in ((axes[0], 0, BENIGN_COLOR), (axes[1], 1, HIGH_COLOR)):
        part = df[df["true_label"] == label].sort_values("prob_high_ensemble").reset_index(drop=True)
        x = np.arange(len(part))
        lo = part[member_cols].min(axis=1)
        hi = part[member_cols].max(axis=1)
        ax.vlines(x, lo, hi, color=MEMBER_COLOR, linewidth=1.2, zorder=1)
        for col in member_cols:
            ax.scatter(x, part[col], s=9, color=MEMBER_COLOR, zorder=2,
                       label="4 members" if col == member_cols[0] else None)
        ax.scatter(x, part["prob_high_refit"], s=40, facecolor="none", edgecolor=TEXT, linewidth=1.1,
                   zorder=3, label="refit")
        ax.scatter(x, part["prob_high_ensemble"], s=40, color=color, edgecolor="white", linewidth=1.2,
                   zorder=4, label="ensemble (average)")
        ax.axhline(0.5, color=TEXT_2, linewidth=0.8, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(c)) for c in part["case_id"]], rotation=90, fontsize=6)
        ax.set_xlim(-1, len(part))
        ax.set_title(f"true {LABEL_NAME[label]} (n={len(part)}), sorted by ensemble probability",
                     fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("case ID")
        _style(ax)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("probability of high-grade")
    axes[0].set_ylim(-0.03, 1.03)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_fold_accuracy(folds: pd.DataFrame, path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(FOLDS))
    members = folds[folds["model"].str.startswith("member_")]
    for i, fold in enumerate(FOLDS):
        vals = members[members["outer_fold"] == fold]["accuracy"].to_numpy()
        # spread the four members sideways so equal accuracies do not hide each other
        ax.scatter(i - 0.30 + 0.06 * np.arange(len(vals)), vals, s=22, color=MEMBER_COLOR, zorder=2,
                   label="each of the 4 members" if i == 0 else None)
    for name, offset, style in (("refit", 0.0, dict(facecolor="none", edgecolor=TEXT, linewidth=1.3)),
                                ("ensemble", 0.18, dict(color=HIGH_COLOR, edgecolor="white", linewidth=1.2))):
        vals = [folds[(folds.outer_fold == f) & (folds.model == name)]["accuracy"].iloc[0] for f in FOLDS]
        ax.scatter(x + offset, vals, s=60, zorder=3, label=name, **style)
    ax.set_xticks(x)
    ax.set_xticklabels([f"outer {f}" for f in FOLDS])
    ax.set_ylabel("test accuracy")
    fig.suptitle("Accuracy per outer fold", fontsize=10, color=TEXT, x=0.02, ha="left")
    lo = folds["accuracy"].min()
    ax.set_ylim(max(0.0, lo - 0.05), 1.01)
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", default="nested_cv_runs", help="--output_dir used by nested_cv.py")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    out = args.out_dir or os.path.join(args.runs_dir, "ensemble_analysis")
    os.makedirs(out, exist_ok=True)

    df = load(args.runs_dir)
    df.to_csv(os.path.join(out, "all_predictions.csv"), index=False)
    folds = fold_table(df)
    folds.to_csv(os.path.join(out, "fold_metrics.csv"), index=False)
    pooled = pooled_table(df, folds)
    pooled.to_csv(os.path.join(out, "pooled_metrics.csv"), index=False)
    changed = changed_cases(df)
    changed.to_csv(os.path.join(out, "changed_cases.csv"), index=False)
    test = mcnemar(df)
    with open(os.path.join(out, "mcnemar.txt"), "w", encoding="utf-8") as handle:
        handle.write(test)

    plot_refit_vs_ensemble(df, os.path.join(out, "refit_vs_ensemble.png"))
    plot_members_per_case(df, os.path.join(out, "members_per_case.png"))
    plot_fold_accuracy(folds, os.path.join(out, "fold_accuracy.png"))

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    show = ["model", "accuracy", "benign_recall", "high_grade_recall", "errors", "brier", "log_loss",
            "mean_confidence", "accuracy_min", "accuracy_max"]
    print("\nPOOLED OVER THE FIVE OUTER FOLDS")
    print(pooled[show].round(4).to_string(index=False))
    print(f"\nCases whose class changed (refit -> ensemble): {len(changed)}")
    if len(changed):
        print(changed.round(3).to_string(index=False))
    print("\n" + test)
    print(f"Written to {out}")


if __name__ == "__main__":
    main()
