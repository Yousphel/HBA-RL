"""
export_step1_per_seed.py - Step 1 per-seed profit for the close-out (scripts/close_step1.sh).

Reads results/logs/eval_*.csv (the Step 1 evaluation logs) and writes outputs/step1_per_seed.csv with the
columns dataset, agent, seed, profit (profit = mean over the 100 fixed evaluation episodes of that seed),
load 0.3 only. Agent names: hba_rl, flat_matched, flat_unmatched, abl2, abl3, random_routing.

    python scripts/export_step1_per_seed.py [--logs results/logs] [--out outputs/step1_per_seed.csv]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import load_episodes, seed_table   # noqa: E402

NAMES = {"HBA-RL": "hba_rl", "Flat PPO (matched)": "flat_matched", "Flat PPO": "flat_unmatched",
         "HBA-RL [abl2_noshaping]": "abl2", "HBA-RL [abl3_zerosubgoal]": "abl3",
         "HBA-RL [random_routing]": "random_routing"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=os.path.join("results", "logs"))
    ap.add_argument("--out", default=os.path.join("outputs", "step1_per_seed.csv"))
    a = ap.parse_args()
    st = seed_table(load_episodes(a.logs))
    st = st[st.method.isin(NAMES)].copy()
    st["agent"] = st.method.map(NAMES)
    out = st[["dataset", "agent", "seed", "profit"]].sort_values(["dataset", "agent", "seed"])
    n = out.groupby(["dataset", "agent"]).seed.nunique()
    print(n.to_string())
    assert (n == 10).all() and len(n) == 12, "expected 6 agents x 2 datasets with 10 seeds each"
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out.to_csv(a.out, index=False, float_format="%.6f")
    print(f"{len(out)} rows -> {a.out}")
