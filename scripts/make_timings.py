"""
make_timings.py - turn the timing runs (results/timings_raw.jsonl, from train_event.py --timing) into the
timings.json that scripts/time_budget.py reads. Run counts come from config/step2_run_matrix.json.

    python scripts/make_timings.py --parallel-jobs 4 --budget-days 8
"""
import argparse
import json
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=os.path.join(ROOT, 'results', 'timings_raw.jsonl'))
    ap.add_argument('--matrix', default=os.path.join(ROOT, 'config', 'step2_run_matrix.json'))
    ap.add_argument('--parallel-jobs', type=int, required=True)
    ap.add_argument('--budget-days', type=float, default=8)
    ap.add_argument('--out', default=os.path.join(ROOT, 'timings.json'))
    a = ap.parse_args()
    raw = [json.loads(l) for l in open(a.raw)]
    spd, dpe = defaultdict(dict), {}
    for r in raw:                                      # last timing run per (agent, nodes) wins
        spd[r['agent']][str(r['nodes'])] = r['sec_per_decision']
        dpe[str(r['nodes'])] = round(r['decisions'] / r['episodes'])
    m = json.load(open(a.matrix))
    runs = defaultdict(int)
    for c in m['cells']:
        for ag in c['agents']:
            runs[(ag, c['nodes'])] += len(m['seeds'])
    missing = [k for k in runs if str(k[1]) not in spd.get(k[0], {})]
    assert not missing, f'no timing run for {missing}'
    out = {'parallel_jobs': a.parallel_jobs, 'budget_days': a.budget_days, 'decisions_per_episode': dpe,
           'sec_per_decision': spd, 'runs': [[ag, n, k] for (ag, n), k in sorted(runs.items())]}
    json.dump(out, open(a.out, 'w'), indent=1)
    print(f'{sum(runs.values())} runs -> {a.out}')
