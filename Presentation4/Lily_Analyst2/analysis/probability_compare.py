import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import comb

m = pd.read_csv("case_comparison.csv")

print(f"Cases: {len(m)}  (benign {int((m.true_label == 0).sum())}, high-grade {int((m.true_label == 1).sum())})")
for d in ["512", "128"]:
    p = m[f"prob_high_grade_{d}"].clip(1e-7, 1 - 1e-7)
    y = m["true_label"]
    ce = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    balanced_ce = (ce[y == 0].mean() + ce[y == 1].mean()) / 2
    brier = ((p - y) ** 2).mean()
    print(f"{d}: accuracy {m[f'correct_{d}'].mean():.4f}  balanced CE {balanced_ce:.4f}  Brier {brier:.4f}")

b = int((m.correct_512 & ~m.correct_128).sum())
c = int((~m.correct_512 & m.correct_128).sum())
n = b + c
p_mc = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
print(f"McNemar exact: {b} right only at 512, {c} right only at 128, p = {p_mc:.3f}")

fig, ax = plt.subplots(figsize=(6.4, 6))
ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", zorder=1)
ax.axhline(0.5, color="0.75", lw=0.8)
ax.axvline(0.5, color="0.75", lw=0.8)
for lab, col, name in [(0, "#2f6db5", "Benign"), (1, "#d9822b", "High-grade")]:
    s = m[m.true_label == lab]
    ok = s.correct_512 & s.correct_128
    ax.scatter(s.prob_high_grade_512[ok], s.prob_high_grade_128[ok], s=34, color=col,
               alpha=0.8, label=f"{name} (true label)", zorder=3)
    ax.scatter(s.prob_high_grade_512[~ok], s.prob_high_grade_128[~ok], s=60,
               facecolors="none", edgecolors=col, lw=1.8, zorder=3)
labels = {50: ("50", (8, -4)), 33: ("33, 44", (8, 2)), 56: ("56", (-22, 6)),
          46: ("46", (-22, -14)), 86: ("86", (8, -4)), 110: ("110", (6, 4))}
for cid, (text, off) in labels.items():
    r = m[m.case_id == cid].iloc[0]
    ax.annotate(text, (r.prob_high_grade_512, r.prob_high_grade_128), xytext=off,
                textcoords="offset points", fontsize=9)
ax.scatter([], [], s=60, facecolors="none", edgecolors="0.3", lw=1.8, label="Wrong in at least one run")
ax.text(0.98, 0.03, "512: high-grade\n128: benign", ha="right", va="bottom", fontsize=8, color="0.45")
ax.text(0.02, 0.97, "512: benign\n128: high-grade", ha="left", va="top", fontsize=8, color="0.45")
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("P(high-grade), 512-length embedding")
ax.set_ylabel("P(high-grade), 128-length embedding")
ax.set_title("Test-case probabilities, 512 vs 128 (99 cases)", fontsize=11)
ax.legend(loc="upper left", bbox_to_anchor=(0.2, 0.72), fontsize=8, frameon=False)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig("prob_512_vs_128.png", dpi=200)
print("Saved prob_512_vs_128.png")
