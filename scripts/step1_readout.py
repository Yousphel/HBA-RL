"""
step1_readout.py - the pre-committed reading of the repair step 1 rerun (pre-commitment form, sections B and C).

Written and committed BEFORE any rerun result exists. It only reads results/logs/eval_*.csv.

  Primary comparison   HBA-RL vs Flat PPO (matched), profit seed means, arrival probability 0.3, per dataset.
  Holm family          per dataset: HBA-RL vs each of Flat PPO (matched), Flat PPO, ABL-2, ABL-3 (Welch, seed means).
  Outcome class        (checked in this order)
                         Hierarchy helps   HBA-RL above, Holm p < 0.05 and Welch 95% CI excludes 0
                         Hierarchy worse   matched Flat PPO above, Holm p < 0.05
                         Equivalent        TOST: 90% CI of the difference inside +/-2% of HBA-RL mean profit
                         Inconclusive      none of the above
                       A significant difference that also lies inside +/-2% is flagged, not reclassified.
  Datasets disagree    both reported; title and abstract follow the less favourable class
                       (helps > equivalent > worse); inconclusive on either dataset -> report to the supervisor.
  Stop rule (control)  random routing below BOTH HBA-RL and Flat PPO (matched), Holm p < 0.05 over these
                       two comparisons, on each dataset. Otherwise the test has no power: stop and report.
  ABL-3                HBA-RL vs zero subgoal, reported whatever the result.

    python scripts/step1_readout.py [--logs results/logs]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from equivalence import holm, tost          # noqa: E402
from stats import load_episodes, seed_table, welch   # noqa: E402

HBA = "HBA-RL"
MATCHED = "Flat PPO (matched)"
ORIGINAL = "Flat PPO"
ABL2 = "HBA-RL [abl2_noshaping]"
ABL3 = "HBA-RL [abl3_zerosubgoal]"
CONTROL = "HBA-RL [random_routing]"
ALPHA = 0.05
RANK = {"Hierarchy helps": 3, "Equivalent": 2, "Hierarchy worse": 1}


def seed_means(st, ds, m):
    return st[(st.dataset == ds) & (st.method == m)].sort_values("seed")["profit"].to_numpy()


def classify(row):
    sig = row["p_holm"] < ALPHA
    if sig and row["diff"] > 0 and row["ci95_low"] > 0:
        return "Hierarchy helps"
    if sig and row["diff"] < 0:
        return "Hierarchy worse"
    if row["tost_equivalent"]:
        return "Equivalent"
    return "Inconclusive"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=os.path.join("results", "logs"))
    ap.add_argument("--out", default=os.path.join("results", "tables", "step1_readout.csv"))
    args = ap.parse_args()
    st = seed_table(load_episodes(args.logs))
    pd.set_option("display.width", 250)

    rows, classes, stop = [], {}, []
    for ds in sorted(st.dataset.unique()):
        have = set(st[st.dataset == ds].method)
        missing = [m for m in (HBA, MATCHED, CONTROL) if m not in have]
        if missing:
            print(f"{ds}: missing {missing}; read-out impossible on this dataset.")
            stop.append(ds)
            continue
        h = seed_means(st, ds, HBA)
        fam = []
        for other in (MATCHED, ORIGINAL, ABL2, ABL3):
            if other not in have:
                print(f"{ds}: {other!r} not found; it leaves the Holm family.")
                continue
            o = seed_means(st, ds, other)
            w = welch(h, o)
            t = tost(o, h)                       # variant minus reference; margin = 2% of HBA-RL mean profit
            fam.append(dict(dataset=ds, family="HBA-RL vs agents", comparison=f"{HBA} vs {other}",
                            n_a=len(h), n_b=len(o), mean_a=h.mean(), mean_b=o.mean(), diff=w["diff"],
                            diff_pct=100 * w["diff"] / o.mean(), p=w["p"], ci95_low=w["ci_low"],
                            ci95_high=w["ci_high"], tost_ci90_low=-t["ci90_high"], tost_ci90_high=-t["ci90_low"],
                            margin=t["margin"], tost_equivalent=t["equivalent"]))
        for r, p in zip(fam, holm([r["p"] for r in fam])):
            r["p_holm"] = p
        prim = next(r for r in fam if r["comparison"].endswith(MATCHED))
        classes[ds] = classify(prim)
        prim["outcome"] = classes[ds]
        if classes[ds] in ("Hierarchy helps", "Hierarchy worse") and prim["tost_equivalent"]:
            prim["outcome"] += " (also inside +/-2%)"
        rows += fam

        ctl = seed_means(st, ds, CONTROL)
        cfam = []
        for ref in (HBA, MATCHED):
            r_ = seed_means(st, ds, ref)
            w = welch(ctl, r_)
            cfam.append(dict(dataset=ds, family="positive control", comparison=f"{CONTROL} vs {ref}",
                             n_a=len(ctl), n_b=len(r_), mean_a=ctl.mean(), mean_b=r_.mean(), diff=w["diff"],
                             diff_pct=100 * w["diff"] / r_.mean(), p=w["p"], ci95_low=w["ci_low"],
                             ci95_high=w["ci_high"]))
        for r, p in zip(cfam, holm([r["p"] for r in cfam])):
            r["p_holm"] = p
            r["outcome"] = "control detected" if (r["diff"] < 0 and p < ALPHA) else "NOT detected"
        if any(r["outcome"] != "control detected" for r in cfam):
            stop.append(ds)
        rows += cfam

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False)
    cols = ["dataset", "comparison", "n_a", "n_b", "mean_a", "mean_b", "diff_pct", "p", "p_holm",
            "ci95_low", "ci95_high", "tost_ci90_low", "tost_ci90_high", "margin", "outcome"]
    print(out[[c for c in cols if c in out.columns]].round(4).to_string(index=False))
    print()
    if stop:
        print(f"STOP RULE: positive control not detected (or arms missing) on {sorted(set(stop))}. "
              "Stop and report to the supervisor; do not read the primary comparison.")
        return
    for ds, c in classes.items():
        print(f"{ds}: {c}")
    if "Inconclusive" in classes.values():
        print("Inconclusive on at least one dataset: report to the supervisor. No extra seeds without written approval.")
    elif len(set(classes.values())) > 1:
        print("Datasets disagree. Title and abstract follow the less favourable class:",
              min(classes.values(), key=RANK.get))
    else:
        print("Both datasets:", next(iter(classes.values())))
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
