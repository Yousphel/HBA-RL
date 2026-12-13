"""
Equivalence check with the confirmed margin (cross-check for equivalence.py).

Input CSV: one row per training seed, columns: dataset, agent, seed, profit
(profit = mean over the fixed evaluation episodes for that seed).

Rule (fixed by the supervisor on 13 Dec 2026):
  diff% = (mean A - mean B) / mean B * 100, B = matched Flat PPO
  Equivalent if the 90% CI of diff% lies inside [-2, +2]  (TOST, alpha = 0.05)

Example:
  python scripts/tost_ci.py --csv outputs/step1_per_seed.csv --dataset criteo \
      --a hba_rl --b flat_matched
"""
import argparse
import numpy as np
import pandas as pd
from scipy import stats


def tost(a, b, margin_pct):
    a, b = np.asarray(a, float), np.asarray(b, float)
    mb = b.mean()
    d = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))   # Welch
    m = margin_pct / 100 * abs(mb)
    p_low = 1 - stats.t.cdf((d + m) / se, df)
    p_high = stats.t.cdf((d - m) / se, df)
    t90 = stats.t.ppf(0.95, df)
    lo, hi = (d - t90 * se) / abs(mb) * 100, (d + t90 * se) / abs(mb) * 100
    return dict(mean_a=a.mean(), mean_b=mb, diff_pct=d / abs(mb) * 100, ci90_low=lo, ci90_high=hi,
                p_tost=max(p_low, p_high), df=df,
                equivalent=bool(lo > -margin_pct and hi < margin_pct))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--margin', type=float, default=2.0)
    x = ap.parse_args()
    d = pd.read_csv(x.csv)
    d = d[d.dataset == x.dataset]
    A, B = d[d.agent == x.a].profit, d[d.agent == x.b].profit
    assert len(A) == 10 and len(B) == 10, f'expected 10 seeds each, got {len(A)} and {len(B)}'
    r = tost(A, B, x.margin)
    for k, v in r.items():
        print(f'{k:>10}: {v:.4f}' if isinstance(v, float) else f'{k:>10}: {v}')
