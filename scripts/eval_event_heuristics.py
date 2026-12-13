"""
eval_event_heuristics.py - the eight heuristics on the Step 2 evaluation windows of one cell.

  python scripts/eval_event_heuristics.py --nodes 20 --load 0.7 --value v1

Writes results/logs_s2/eval_N{N}_L{load}_{value}_{heuristic}_seed0.csv (same columns as train_event.py).
Heuristics are deterministic, so seed is 0. Priority-Based follows config/step2_settings.json
(priority_heuristic: 'value' = job value stands in for priority, 'drop' = not run).
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd   # noqa: E402

from baselines.event_heuristics import NAMES, Heuristic            # noqa: E402
from env.alibaba_env import TraceWorkload, episode_metrics, load_settings   # noqa: E402

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nodes', type=int, required=True)
    ap.add_argument('--load', type=float, required=True)
    ap.add_argument('--value', default='v1', choices=['v1', 'v2', 'v3'])
    ap.add_argument('--data', default=os.path.join(ROOT, 'data', 'alibaba'))
    ap.add_argument('--settings', default=os.path.join(ROOT, 'config', 'step2_settings.json'))
    ap.add_argument('--allow-unconfirmed', action='store_true')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results'))
    a = ap.parse_args()
    s = load_settings(a.settings)
    if s['status'] != 'CONFIRMED' and not a.allow_unconfirmed:
        sys.exit('config/step2_settings.json is UNCONFIRMED: wait for the supervisor.')
    tw = TraceWorkload(a.data, a.nodes, settings=s)
    env, rew = tw.make_env()
    cell = f'N{a.nodes}_L{a.load}_{a.value}'
    log_dir = os.path.join(a.out, 'logs_s2')
    os.makedirs(log_dir, exist_ok=True)
    names = [n for n in NAMES if not (n == 'Priority-Based' and s['priority_heuristic']['value'] == 'drop')]
    for name in names:
        h = Heuristic(name, rew.cost_per_hour)
        rows = []
        for w in tw.eval_windows():
            h.reset()
            o = env.reset(tw.jobs(w, a.load, a.value))
            while o is not None:
                o, *_ = env.step(h.act(env, o))
            rows.append(dict(cell=cell, agent=name, seed=0, window=w, **episode_metrics(env, rew)))
        out = os.path.join(log_dir, f'eval_{cell}_{name}_seed0.csv')
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f'{cell} {name}: {len(rows)} windows -> {out}')
