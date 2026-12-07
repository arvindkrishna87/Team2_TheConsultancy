import pandas as pd

BASE = "/home/oky0687/stat390/p4_choice2/runs"

def load(run):
    parts = []
    for fold in "ABCDE":
        d = pd.read_csv(f"{BASE}/{run}/nested_cv_runs/outer_{fold}/predictions.csv")
        d["fold"] = fold
        parts.append(d)
    return pd.concat(parts)

m = load("run512").merge(load("run128"), on=["case_id", "true_label", "fold"],
                         suffixes=("_512", "_128"))
m["changed"] = m["predicted_label_512"] != m["predicted_label_128"]
m["shift"] = m["prob_high_grade_128"] - m["prob_high_grade_512"]
m.to_csv("case_comparison.csv", index=False)

cols = ["fold", "case_id", "true_label", "prob_high_grade_512", "prob_high_grade_128"]
print("Cases:", len(m))
print("\nWrong at 512:\n", m.loc[~m["correct_512"], cols].to_string(index=False))
print("\nWrong at 128:\n", m.loc[~m["correct_128"], cols].to_string(index=False))
print("\nPrediction changed:\n", m.loc[m["changed"], cols].to_string(index=False))
print("\nBiggest probability shifts:\n",
      m.reindex(m["shift"].abs().sort_values(ascending=False).index).head(10)[cols + ["shift"]].to_string(index=False))
