"""V1 tail check (supervisor, 13 Dec 2026): draw 1,000,000 values from data/v1_value_quantiles.csv the way
data/make_alibaba_workload.py does (inverse CDF, np.interp) and compare the mean with the mean of the
160,000 training-split values (274.82, printed by scripts/make_v1_quantiles.py). Pass: gap 2% or less."""
import numpy as np, pandas as pd
q = pd.read_csv("data/v1_value_quantiles.csv")["value"].to_numpy()
u = np.random.default_rng(0).uniform(0, 1, 1_000_000)
v = np.interp(u, np.linspace(0, 1, len(q)), q)
ref = 274.82
gap = 100 * (v.mean() - ref) / ref
print(f"quantiles in table : {len(q)}")
print(f"drawn mean         : {v.mean():.2f}  (1,000,000 draws, seed 0)")
print(f"training-split mean: {ref:.2f}")
print(f"gap                : {gap:+.2f}%  (against 275: {100 * (v.mean() - 275) / 275:+.2f}%)")
print("PASS (gap 2% or less): 101 quantiles kept" if abs(gap) <= 2 else "FAIL: rebuild with 1001 quantiles")
