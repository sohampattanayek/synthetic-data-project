"""Largest-class rate and train-on-real accuracy on the test split, per dataset and seed.

A classifier that always predicts the most common class scores the largest-class rate.
Synthetic-data TSTR near this rate means the synthetic rows carry little usable
information about the label (brief section K). Needs the raw files in data/ (see data.py).

Usage: python dataset_baselines.py --out results/datasets_analysis/baselines.csv
"""
import argparse, json
import pandas as pd
from sklearn.model_selection import train_test_split
from data import load_dataset

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["adult", "credit", "covertype"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/datasets_analysis/baselines.csv")
    a = ap.parse_args()
    rows = []
    for d in a.datasets:
        for s in a.seeds:
            df, _, _, t = load_dataset(d, 10000, s)   # same subsample and split as run_experiment.py
            _, rest = train_test_split(df, test_size=0.4, random_state=s, stratify=df[t])
            _, test = train_test_split(rest, test_size=0.5, random_state=s, stratify=rest[t])
            ctrl = "results/ctrl_s%d" % s if d == "adult" else f"results/{d}/ctrl_s{s}"
            try:
                real = json.load(open(f"{ctrl}/summary.json"))["downstream_accuracy_on_real_test"]["train_real"]
            except (FileNotFoundError, KeyError):
                real = float("nan")
            rows.append(dict(dataset=d, seed=s, n_classes=test[t].nunique(),
                             largest_class_rate=round(float(test[t].value_counts(normalize=True).max()), 4),
                             train_on_real=real))
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out.to_string(index=False))

if __name__ == "__main__":
    main()
