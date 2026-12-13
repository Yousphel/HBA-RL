"""
Profit formula, job expiry and the loader's empty-GPU rule (Step 2). No torch needed.
    python -m pytest tests/test_event_profit.py -q
"""
import os
import tempfile

import numpy as np
import pandas as pd

from env.alibaba_env import ProfitReward, episode_metrics
from env.event_scheduler import EventClusterEnv, Job

CAPS = [[96, 8, 512], [64, 2, 256], [32, 2, 128]]
COST = [2.5, 0.75, 0.75]


def jobs(n=300, seed=0):
    rng = np.random.default_rng(seed)
    out, t = [], 0.0
    for i in range(n):
        t += rng.exponential(30)
        d = rng.lognormal(6, 1)
        v = rng.lognormal(4, 1)
        out.append(Job(i, t, d, cpu=float(rng.choice([2, 4, 8, 16])), gpu=float(rng.choice([0, 0.5, 1, 2])),
                       mem=float(rng.uniform(4, 64)), value=v, deadline=t + d * rng.uniform(1.5, 4.0), penalty=0.2 * v))
    return out


def env_with_expiry():
    r = ProfitReward(COST)
    return EventClusterEnv(CAPS, reward_fn=r, expire_fn=r.expire), r


def play(env, js, seed=1):
    rng = np.random.default_rng(seed)
    o, total = env.reset(js), 0.0
    while o is not None:
        o, rr, _, _ = env.step(int(rng.choice(np.flatnonzero(o['mask']))))
        total += rr
    return total


def test_reward_sum_equals_profit_decomposition():
    env, r = env_with_expiry()
    total = play(env, jobs())
    m = episode_metrics(env, r)
    assert abs(total - m['profit']) < 1e-6
    assert abs(m['profit'] - (m['revenue'] - m['penalties'] - m['cost'])) < 1e-6
    assert m['on_time'] + m['late'] + m['expired'] == m['jobs']
    assert m['expired'] > 0 and m['late'] >= 0


def test_expired_jobs_never_start_and_pay_full_penalty():
    env, r = env_with_expiry()
    play(env, jobs())
    exp = [j for j in env.jobs if j.expired]
    assert exp and all(j.start < 0 and j.finish < 0 for j in exp)
    assert all(j not in n.queue for n in env.nodes for j in exp)
    assert all(r.expire(j) == -j.penalty for j in exp)


def test_late_penalty_and_cost_formula():
    r = ProfitReward(COST)
    j = Job(0, 0.0, 3600.0, 4, 1, 16, value=100.0, deadline=7200.0, penalty=20.0)
    j.node, j.start, j.finish = 1, 0.0, 3600.0                      # on time, 1 hour on a 0.75 node
    assert r(j) == 100.0 - 0.75
    j.start, j.finish = 7200.0, 10800.0                              # 3600 s late, budget 7200 s -> half penalty
    assert abs(r(j) - (-10.0 - 0.75)) < 1e-9
    j.start, j.finish = 20000.0, 23600.0                             # very late: penalty capped at 20
    assert abs(r(j) - (-20.0 - 0.75)) < 1e-9


def test_without_expiry_every_job_finishes():
    r = ProfitReward(COST)
    env = EventClusterEnv(CAPS, reward_fn=r)
    play(env, jobs())
    assert all(j.finish >= j.start >= j.arrival for j in env.jobs)
    assert env.decisions == 2 * len(env.jobs)


def test_loader_empty_gpu_request_counts_as_zero():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data'))
    from make_alibaba_workload import load_jobs
    d = tempfile.mkdtemp()
    pd.DataFrame([['j1', 'i', 'u', 'Terminated', 0, 100], ['j2', 'i', 'u', 'Terminated', 5, 50]]).to_csv(
        os.path.join(d, 'pai_job_table.csv'), header=False, index=False)
    pd.DataFrame([['j1', 'ps', 1, 'Terminated', 1, 90, 600, 20, None, ''],         # parameter server, empty GPU
                  ['j1', 'worker', 2, 'Terminated', 1, 90, 400, 10, 50, 'T4'],
                  ['j2', 'worker', 1, 'Terminated', 6, 40, None, 10, 100, 'T4']]   # no CPU request -> job dropped
                 ).to_csv(os.path.join(d, 'pai_task_table.csv'), header=False, index=False)
    df, n = load_jobs(d, True)
    assert list(df.job_name) == ['j1']
    assert df.cpu.iloc[0] == 6 + 8 and df.gpu.iloc[0] == 1.0 and df.mem.iloc[0] == 20 + 20
    df_old, _ = load_jobs(d, False)                                    # the pack's original rule drops the PS row
    assert df_old.cpu.iloc[0] == 8
