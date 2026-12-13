"""
Set the Step 2 training length from timing runs (pre-approved rule).

Rule: every learned run gets the SAME number of training decisions D at every
cluster size. D is the largest value (rounded down to a multiple of 10,000) that
lets the whole run matrix finish inside the compute budget.

1. Time a short training run of each agent at each cluster size (timing only,
   do not look at rewards). Record seconds per training decision.
2. Fill timings.json, for example:
   {"parallel_jobs": 2, "budget_days": 8,
    "decisions_per_episode": {"5": 200, "20": 800, "50": 2000},
    "sec_per_decision": {"hba_rl": {"5": 0.004, "20": 0.006, "50": 0.011},
                         "flat_matched": {...}, "flat_unmatched": {...},
                         "abl3": {...}, "random_routing": {...}},
    "runs": [["hba_rl", 5, 10], ["flat_matched", 5, 10], ...]}
   "runs" = [agent, nodes, number of runs] for the frozen run matrix.
3. python scripts/time_budget.py timings.json
"""
import json, math, sys

c = json.load(open(sys.argv[1]))
budget = c['budget_days'] * 86400 * c['parallel_jobs']
per_decision_total = sum(n * c['sec_per_decision'][a][str(N)] for a, N, n in c['runs'])
D = int(budget / per_decision_total // 10000 * 10000)
print(f'decisions per run D = {D:,}')
for N, dpe in c['decisions_per_episode'].items():
    print(f'  N={N:>3}: {math.floor(D / dpe):,} training episodes ({dpe} decisions per episode)')
hours = per_decision_total * D / c['parallel_jobs'] / 3600
print(f'expected wall-clock: {hours:.1f} h with {c["parallel_jobs"]} parallel jobs')
if D < 100000:
    print('WARNING: D below 100,000. Report to the supervisor before freezing.')
