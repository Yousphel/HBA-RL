"""
Step 2 environment: the event simulator (env/event_scheduler.py) driven by the Alibaba trace workload
(data/make_alibaba_workload.py), with the profit formula of the Step 1 environment (Eq. 1).

  profit = revenue - penalties - operating cost
    on time  (finish <= deadline)     : revenue = value
    late     (finish  > deadline)     : penalty = penalty_j * min((finish - deadline) / (deadline - arrival), 1)
    expired  (deadline passes queued) : penalty = penalty_j  (full), the job leaves the queue
    cost                              : node cost per hour * run hours of every started job
  SLA = 1 - (late + expired) / (on time + late + expired)   (Eq. 2)

Step 1 equivalents (env/hrl_scheduler_simulation.py): revenue on time, pro-rata late penalty capped at the
full penalty, FIX5 (expired jobs pay the full penalty), FIX3 (operating cost per running job), deadline
measured from arrival. The trace has no prices or penalties, so the penalty ratio, the node costs and
whether jobs expire are read from config/step2_settings.json (to be confirmed by the supervisor).
"""
import json
import os

import numpy as np
import pandas as pd

from env.event_scheduler import EventClusterEnv, Job

SETTINGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config', 'step2_settings.json')


def load_settings(path=SETTINGS):
    return json.load(open(path))


def node_costs(nodes, s):
    c = s['node_cost_per_hour']
    return np.array([c['large'] if n['cap_gpu'] >= c['large_if_gpus_at_least'] else c['small'] for n in nodes],
                    dtype=float)


class ProfitReward:
    """Completion reward (revenue or late penalty, minus run cost) of the Step 1 profit formula."""

    def __init__(self, cost_per_hour):
        self.cost_per_hour = np.asarray(cost_per_hour, dtype=float)

    def __call__(self, job):
        return self.revenue(job) - self.late_penalty(job) - self.cost(job)

    @staticmethod
    def on_time(job):
        return job.finish <= job.deadline + 1e-9

    def revenue(self, job):
        return job.value if self.on_time(job) else 0.0

    def late_penalty(self, job):
        if self.on_time(job):
            return 0.0
        budget = max(job.deadline - job.arrival, 1e-9)
        return job.penalty * min((job.finish - job.deadline) / budget, 1.0)

    def cost(self, job):
        return self.cost_per_hour[job.node] * job.duration / 3600.0

    @staticmethod
    def expire(job):
        return -job.penalty


def episode_metrics(env, reward):
    """Profit decomposition of the finished episode (sums of the same terms the rewards were built from)."""
    done = [j for j in env.jobs if j.finish >= 0]
    exp = [j for j in env.jobs if j.expired]
    ontime = sum(1 for j in done if reward.on_time(j))
    late = len(done) - ontime
    revenue = sum(reward.revenue(j) for j in done)
    pen_late = sum(reward.late_penalty(j) for j in done)
    pen_exp = sum(j.penalty for j in exp)
    cost = sum(reward.cost(j) for j in done)
    finished = ontime + late + len(exp)
    waits = [j.start - j.arrival for j in done]
    return dict(profit=revenue - pen_late - pen_exp - cost, revenue=revenue, penalties=pen_late + pen_exp,
                cost=cost, completed=len(done), on_time=ontime, late=late, expired=len(exp),
                sla_pct=100.0 * (1 - (late + len(exp)) / finished) if finished else 100.0,
                mean_wait_min=float(np.mean(waits)) / 60 if waits else 0.0, decisions=env.decisions,
                jobs=len(env.jobs))


class TraceWorkload:
    """Jobs of one cluster size (jobs_N{N}.csv), cut into windows as in workload_config.json."""

    def __init__(self, data_dir, N, settings=None, cfg=None):
        self.s = settings or load_settings()
        self.cfg = cfg or json.load(open(os.path.join(data_dir, 'workload_config.json')))
        self.N = int(N)
        self.cc = self.cfg['clusters'][str(self.N)]
        d = pd.read_csv(os.path.join(data_dir, self.cc['jobs_csv']))
        self.cols = {c: d[c].to_numpy(float) for c in ('arrival', 'duration', 'cpu', 'gpu', 'mem', 'slack',
                                                        'v1', 'v2', 'v3')}
        self.W = int(self.cc['window_size'])
        self.train_windows = list(self.cc['train_windows'])
        self.test_windows = list(self.cc['test_windows'])

    def eval_windows(self, n=None):
        """n test windows spread evenly over the test period (all of them if there are fewer)."""
        n = n or self.s['eval_windows']['value']
        tw = self.test_windows
        if len(tw) <= n:
            return list(tw)
        return [tw[i] for i in np.linspace(0, len(tw) - 1, n).round().astype(int)]

    def jobs(self, start, load, value='v1'):
        """One episode: W consecutive jobs from `start`, inter-arrival gaps compressed for the target load."""
        c = self.cc['compression'][str(load)]
        sl = slice(start, start + self.W)
        arr = self.cols['arrival'][sl]
        arr = (arr - arr[0]) / c
        dur, cpu, gpu, mem = (self.cols[k][sl] for k in ('duration', 'cpu', 'gpu', 'mem'))
        val, slack = self.cols[value][sl], self.cols['slack'][sl]
        return [Job(i, float(arr[i]), float(dur[i]), float(cpu[i]), float(gpu[i]), float(mem[i]), float(val[i]),
                    float(arr[i] + dur[i] * slack[i]), penalty=float(self.s['penalty_ratio']['value'] * val[i]))
                for i in range(len(arr))]

    def make_env(self):
        nodes = self.cc['nodes']
        caps = [[n['cap_cpu'], n['cap_gpu'], n['cap_mem']] for n in nodes]
        reward = ProfitReward(node_costs(nodes, self.s))
        env = EventClusterEnv(caps, queue_slots=self.s['queue_slots']['value'], reward_fn=reward,
                              expire_fn=reward.expire if self.s['job_expiry']['value'] else None)
        return env, reward
