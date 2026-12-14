"""
train_event.py - train and evaluate one learned agent on the Step 2 trace environment.

  python scripts/train_event.py --agent hba_rl --nodes 20 --load 0.7 --value v1 --seed 7 --decisions 400000

Agents: hba_rl, flat_matched, flat_unmatched, abl3, random_routing (agents/event_agents.py).
Training: episodes from the training windows (drawn with the training seed), PPO update every
`update_every_episodes` episodes (config/step2_settings.json), until `--decisions` training decisions.
Evaluation: the evaluation windows of the test period, deterministic actions, the same windows for every
agent and heuristic. Writes
  results/logs_s2/eval_N{N}_L{load}_{value}_{agent}_seed{seed}.csv   one row per evaluation window
  results/runs_s2/N{N}_L{load}_{value}/{agent}/seed{seed}/           run_config.json, train.csv, model.pt,
                                                                      eval_summary.json (incl. decision times)
--timing D: train D decisions only, report seconds per training decision, no evaluation, no rewards shown.
Full runs need config/step2_settings.json status CONFIRMED (supervisor). --allow-unconfirmed is for tests
and timing only, and then --checkpoint and --macro-loss must be given on the command line.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402
import torch                # noqa: E402

from agents.event_agents import AGENTS, make_agent       # noqa: E402
from env.alibaba_env import TraceWorkload, episode_metrics, load_settings   # noqa: E402
from env.event_scheduler import ROUTE, Credit            # noqa: E402


def run_episode(env, agent, jobs, credit=None, deterministic=False, timer=None):
    o = env.reset(jobs)
    while o is not None:
        t0 = time.perf_counter()
        a, sg = agent.act(o, credit=credit, deterministic=deterministic)
        if timer is not None:
            timer[o['type']].append(time.perf_counter() - t0)
        o, r, done, _ = env.step(a, subgoal=sg)
        if credit is not None:
            credit.add(r)
    if credit is not None:
        agent.end_episode()


def evaluate(env, rew, agent, tw, load, value, name, seed, cell, out_csv):
    torch.set_num_threads(1)
    timer = {ROUTE: [], 1: []}
    rows = []
    for w in tw.eval_windows():
        run_episode(env, agent, tw.jobs(w, load, value), deterministic=True, timer=timer)
        rows.append(dict(cell=cell, agent=name, seed=seed, window=w, **episode_metrics(env, rew)))
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    def stats(x):
        x = np.asarray(x[500:] if len(x) > 1500 else x) * 1000
        return {'n': int(len(x)), 'median_ms': float(np.median(x)), 'p95_ms': float(np.percentile(x, 95))}
    return {'profit_mean': float(df.profit.mean()), 'windows': int(len(df)),
            'decision_time_route': stats(timer[ROUTE]), 'decision_time_pick': stats(timer[1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--agent', required=True, choices=AGENTS)
    ap.add_argument('--nodes', type=int, required=True)
    ap.add_argument('--load', type=float, required=True)
    ap.add_argument('--value', default='v1', choices=['v1', 'v2', 'v3'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--decisions', type=int, default=0, help='training decisions D (from scripts/time_budget.py)')
    ap.add_argument('--data', default=os.path.join(ROOT, 'data', 'alibaba'))
    ap.add_argument('--settings', default=os.path.join(ROOT, 'config', 'step2_settings.json'))
    ap.add_argument('--allow-unconfirmed', action='store_true')
    ap.add_argument('--checkpoint', choices=['final', 'best_smoothed'])
    ap.add_argument('--macro-loss', choices=['step1', 'joint'])
    ap.add_argument('--timing', type=int, default=0, help='train this many decisions, report time only')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()

    s = load_settings(a.settings)
    if s['status'] != 'CONFIRMED' and not a.allow_unconfirmed:
        sys.exit('config/step2_settings.json is UNCONFIRMED: full runs wait for the supervisor (see the file).')
    ckpt = a.checkpoint or s['checkpoint']['value']
    mloss = a.macro_loss or s['macro_loss']['value']
    if ckpt is None or mloss is None:
        sys.exit('checkpoint and macro_loss are not set in the settings: give --checkpoint and --macro-loss.')
    if s['status'] == 'CONFIRMED' and (a.checkpoint or a.macro_loss):
        sys.exit('settings are CONFIRMED: do not override them on the command line.')

    torch.set_num_threads(1)
    cell = f'N{a.nodes}_L{a.load}_{a.value}'
    run_dir = os.path.join(a.out, 'runs_s2', cell, a.agent, f'seed{a.seed}')
    log_dir = os.path.join(a.out, 'logs_s2')
    out_csv = os.path.join(log_dir, f'eval_{cell}_{a.agent}_seed{a.seed}.csv')
    if not a.timing and os.path.exists(os.path.join(run_dir, 'eval_summary.json')) and not a.force:
        print(f'done already: {run_dir}')
        return
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    tw = TraceWorkload(a.data, a.nodes, settings=s)
    env, rew = tw.make_env()
    D = a.timing or a.decisions
    assert D > 0, 'give --decisions (or --timing)'
    every = s['update_every_episodes']['value']
    total_updates = max(1, int(np.ceil(D / (2 * tw.W * every))))
    agent = make_agent(a.agent, a.nodes, K=s['queue_slots']['value'], seed=a.seed, total_updates=total_updates,
                       macro_loss=mloss)
    rng = np.random.default_rng(a.seed)

    config = dict(vars(a), cell=cell, checkpoint=ckpt, macro_loss=mloss, settings=s,
                  parameters=agent.n_parameters(), window_size=tw.W, update_every_episodes=every,
                  workload_sha256=tw.cc['sha256'], eval_windows=tw.eval_windows(),
                  torch=torch.__version__, numpy=np.__version__)
    json.dump(config, open(os.path.join(run_dir, 'run_config.json'), 'w'), indent=1, default=str)

    decisions, ep, rows, upd_means, best, best_state, best_ep = 0, 0, [], [], -np.inf, None, 0
    t_start = time.time()
    while decisions < D:
        start = int(rng.choice(tw.train_windows))
        credit = Credit()
        run_episode(env, agent, tw.jobs(start, a.load, a.value), credit=credit)
        decisions += env.decisions
        ep += 1
        if not a.timing:
            rows.append(dict(episode=ep, window=start, cumulative_decisions=decisions, **episode_metrics(env, rew)))
        if ep % every == 0:
            agent.update()
            if not a.timing and ckpt == 'best_smoothed':
                upd_means.append(float(np.mean([r['profit'] for r in rows[-every:]])))
                sm = float(np.mean(upd_means[-10:]))
                if sm > best:                       # Step 1 rule: best 10-update moving mean of training profit
                    best, best_state, best_ep = sm, torch_copy(agent.state_dict()), ep
    if ep % every:
        agent.update()
    secs = time.time() - t_start

    if a.timing:
        res = {'agent': a.agent, 'nodes': a.nodes, 'decisions': decisions, 'seconds': secs,
               'sec_per_decision': secs / decisions, 'episodes': ep}
        print(json.dumps(res))
        with open(os.path.join(a.out, 'timings_raw.jsonl'), 'a') as f:
            f.write(json.dumps(res) + '\n')
        return

    pd.DataFrame(rows).to_csv(os.path.join(run_dir, 'train.csv'), index=False)
    if ckpt == 'best_smoothed' and best_state is not None:
        agent.load_state_dict(best_state)
    torch.save(agent.state_dict(), os.path.join(run_dir, 'model.pt'))
    summary = evaluate(env, rew, agent, tw, a.load, a.value, a.agent, a.seed, cell, out_csv)
    summary.update(training_decisions=decisions, training_episodes=ep, training_minutes=secs / 60,
                   checkpoint=ckpt, best_episode=best_ep if ckpt == 'best_smoothed' else ep)
    json.dump(summary, open(os.path.join(run_dir, 'eval_summary.json'), 'w'), indent=1)
    print(f'{cell} {a.agent} seed {a.seed}: {ep} episodes, {decisions} decisions, {secs / 60:.1f} min -> {out_csv}')


def torch_copy(sd):
    if isinstance(sd, dict):
        return {k: torch_copy(v) for k, v in sd.items()}
    if isinstance(sd, list):
        return [torch_copy(v) for v in sd]
    return sd.detach().clone() if torch.is_tensor(sd) else sd


if __name__ == '__main__':
    main()
