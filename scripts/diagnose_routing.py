"""
diagnose_routing.py - DIAGNOSTIC ONLY, written after the Step 2 read-out (21 Dec 2026). It changes no
result, setting or table of the frozen read-out; it explains it.

For one trained run (run_config.json + model.pt) it replays the same test windows twice:
  argmax   the frozen evaluation: every decision takes the most likely action (as in the read-out)
  sample_route  only the ROUTE decisions (node and strategic actions) are drawn; PICK stays argmax
  sample   every decision is drawn from the policy, as during training (fixed torch seed)
and records, per window, the profit and SLA metrics and how the ROUTE decisions spread over the nodes
(share of jobs sent to the busiest node, number of nodes that received a job). It also summarises the
training curve (train.csv), if present: mean profit and SLA in the first and last 10% of episodes.

    python scripts/diagnose_routing.py --run-dir <.../runs_s2/N20_L0.5_v1/hba_rl/seed7> --data data/alibaba
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from agents.event_agents import make_agent                                # noqa: E402
from env.alibaba_env import TraceWorkload, episode_metrics, load_settings  # noqa: E402
from env.event_scheduler import ROUTE                                     # noqa: E402


def replay(env, rew, agent, tw, load, value, mode, windows):
    rows = []
    for w in windows:
        o = env.reset(tw.jobs(w, load, value))
        routed = []
        while o is not None:
            det = mode == 'argmax' or (mode == 'sample_route' and o['type'] != ROUTE)
            a, sg = agent.act(o, deterministic=det)
            if o['type'] == ROUTE:
                routed.append(a)
            o, r, done, _ = env.step(a, subgoal=sg)
        counts = np.bincount(routed, minlength=env.N if hasattr(env, 'N') else 1)
        rows.append(dict(window=w, **episode_metrics(env, rew), busiest_node_share=counts.max() / max(1, counts.sum()),
                         nodes_used=int((counts > 0).sum())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--data', default=os.path.join(ROOT, 'data', 'alibaba'))
    ap.add_argument('--settings', default=os.path.join(ROOT, 'config', 'step2_settings.json'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'diagnostic_s2'))
    a = ap.parse_args()
    torch.set_num_threads(1)
    rc = json.load(open(os.path.join(a.run_dir, 'run_config.json')))
    s = load_settings(a.settings)
    tw = TraceWorkload(a.data, rc['nodes'], settings=s)
    if tw.cc['sha256'] != rc['workload_sha256']:
        sys.exit('workload files differ from the ones used in training')
    env, rew = tw.make_env()
    agent = make_agent(rc['agent'], rc['nodes'], K=s['queue_slots']['value'], seed=rc['seed'], total_updates=1,
                       macro_loss=rc['macro_loss'])
    agent.load_state_dict(torch.load(os.path.join(a.run_dir, 'model.pt'), map_location='cpu'))
    windows = rc['eval_windows']
    tag = f"{rc['cell']}_{rc['agent']}_seed{rc['seed']}"
    os.makedirs(a.out, exist_ok=True)
    lines = [f'diagnostic {tag}: {rc["nodes"]} nodes, {len(windows)} test windows']
    for mode in ('argmax', 'sample_route', 'sample'):
        torch.manual_seed(0)
        d = replay(env, rew, agent, tw, rc['load'], rc['value'], mode, windows)
        d.to_csv(os.path.join(a.out, f'{tag}_{mode}.csv'), index=False)
        lines.append(f'  {mode:12s}: profit {d.profit.mean():12.1f}  sla_pct {d.sla_pct.mean():5.1f}  '
                     f'expired/window {d.expired.mean():6.1f}  busiest-node share {d.busiest_node_share.mean():.2f}  '
                     f'nodes used {d.nodes_used.mean():5.1f} of {rc["nodes"]}')
    tr = os.path.join(a.run_dir, 'train.csv')
    if os.path.exists(tr):
        t = pd.read_csv(tr)
        k = max(1, len(t) // 10)
        lines.append(f'  training ({len(t)} episodes): profit first 10% {t.profit.head(k).mean():.1f} -> last 10% '
                     f'{t.profit.tail(k).mean():.1f}; sla_pct {t.sla_pct.head(k).mean():.1f} -> {t.sla_pct.tail(k).mean():.1f}')
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(a.out, f'{tag}_summary.txt'), 'w') as f:
        f.write(text + '\n')


if __name__ == '__main__':
    main()
