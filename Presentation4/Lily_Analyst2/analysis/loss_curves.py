import glob, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/home/oky0687/stat390/p4_choice2/runs"
RUNS = {"512": "run512", "128": "run128"}

def selected_curves(run, fold):
    d = f"{BASE}/{run}/nested_cv_runs/outer_{fold}"
    bp = json.load(open(f"{d}/best_params.json"))
    target, ep = bp["mean_val_at_selected"], bp["selected_epochs"]
    best, best_err = None, np.inf
    for f in sorted(glob.glob(f"{d}/study*/curves/trial_*.npz")):
        mc = np.load(f)["mean_curve"]
        if len(mc) >= ep and abs(mc[ep - 1] - target) < best_err:
            best, best_err = f, abs(mc[ep - 1] - target)
    z = np.load(best)
    inner = sorted(k.split("_")[-1] for k in z.files if k.startswith("val_epochs_"))
    n = min(len(z[f"val_epochs_{g}"]) for g in inner)
    train = np.array([z[f"train_epochs_{g}"][:n] for g in inner])
    val = np.array([z[f"val_epochs_{g}"][:n] for g in inner])
    return train, val, ep, best, best_err

rows = []
for fold in "ABCDE":
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (dim, run) in zip(axes, RUNS.items()):
        tr, va, ep, src, err = selected_curves(run, fold)
        x = np.arange(1, tr.shape[1] + 1)
        for v in va:
            ax.plot(x, v, color="tab:orange", alpha=0.25, lw=1)
        ax.plot(x, tr.mean(0), color="tab:blue", lw=2, label="train (mean of 4)")
        ax.plot(x, va.mean(0), color="tab:orange", lw=2, label="validation (mean of 4)")
        ax.axvline(ep, color="gray", ls="--", lw=1, label=f"selected epoch {ep}")
        ax.set_title(f"Fold {fold}: embedding {dim}")
        ax.set_xlabel("epoch")
        mt, mv = tr.mean(0), va.mean(0)
        rows.append(dict(fold=fold, embed=dim, selected_epoch=ep,
                         train_at_sel=mt[ep - 1], val_at_sel=mv[ep - 1],
                         gap_at_sel=mv[ep - 1] - mt[ep - 1],
                         val_jumpiness=np.mean(np.abs(np.diff(mv[:ep]))) if ep > 1 else np.nan,
                         match_error=err, source=src.split("nested_cv_runs/")[1]))
    axes[0].set_ylabel("loss")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"loss_curves_fold{fold}.png", dpi=150)
    plt.close(fig)

df = pd.DataFrame(rows)
df.to_csv("loss_summary.csv", index=False)
print(df.drop(columns="source").round(4).to_string(index=False))
print("\nAverage over the 5 folds:")
print(df.groupby("embed")[["train_at_sel", "val_at_sel", "gap_at_sel", "val_jumpiness"]].mean().round(4))
