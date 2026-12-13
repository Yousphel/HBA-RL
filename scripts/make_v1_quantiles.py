"""
make_v1_quantiles.py - the derived summary of the Criteo value distribution (supervisor decision D2).

V1 in Step 2 draws job values from this table; no raw Criteo row is released. The values are those the
Step 1 Criteo environment gives each row of the TRAINING split (first 160,000 rows of the 200,000-row
extract), with the same formula as env/criteo.py:
    priority p = clip(clip(|I2| / (|I2| + 1000), 0.05, 0.90) + 0.15 * label, 0.05, 1.0)
    value      = clip(|I2| * (1 + p), 50, 5000);  missing I2 -> 500;  I2 = 0 -> Exponential(mean 500)
The I2 = 0 rows use a fixed generator (seed 0), so the table is reproducible.

    python scripts/make_v1_quantiles.py --criteo criteo [--out data/v1_value_quantiles.csv]
Writes 101 quantiles (0, 0.01, ..., 1) and prints the SHA-256 of the extract it read.
"""
import argparse
import hashlib
import os

import numpy as np
import pandas as pd

EXTRACT_SHA256 = "69824b15277d6dd1cfc1bba0ab9e2874f11556942e86fbaaa04a0514c18d9bd0"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--criteo", default="criteo", help="folder with the 200,000-row extract train.txt")
    ap.add_argument("--out", default=os.path.join("data", "v1_value_quantiles.csv"))
    a = ap.parse_args()
    path = os.path.join(a.criteo, "train.txt")
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print("extract SHA-256:", sha, "(matches the paper)" if sha == EXTRACT_SHA256 else "(DIFFERENT from the paper)")
    df = pd.read_csv(path, sep="\t", header=None, usecols=[0, 2], names=["label", "I2"], nrows=200_000)
    df = df.iloc[:160_000]                                   # training split, as in env/criteo.py
    label = pd.to_numeric(df.label, errors="coerce").fillna(0).astype(int).to_numpy()
    i2 = pd.to_numeric(df.I2, errors="coerce").fillna(500.0).to_numpy(float)
    spend = np.clip(np.abs(i2) / (np.abs(i2) + 1000.0), 0.05, 0.90)
    p = np.clip(spend + 0.15 * label, 0.05, 1.0)
    v = np.clip(np.abs(i2) * (1.0 + p), 50.0, 5000.0)
    zero = i2 == 0
    v[zero] = np.random.default_rng(0).exponential(500.0, zero.sum())
    q = pd.DataFrame({"q": np.round(np.linspace(0, 1, 101), 2), "value": np.quantile(v, np.linspace(0, 1, 101))})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    q.to_csv(a.out, index=False, float_format="%.4f")
    print(f"rows {len(v):,} | I2 = 0: {zero.mean():.1%} | at 50: {(v == 50).mean():.1%} | at 5000: {(v == 5000).mean():.1%} "
          f"| mean {v.mean():.2f} | median {np.median(v):.2f}")
    print(f"101 quantiles -> {a.out}")
