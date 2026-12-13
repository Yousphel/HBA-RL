"""Run: python -m pytest tests/test_event_env.py -q"""
import numpy as np
from env.event_scheduler import EventClusterEnv, Job, ROUTE, PICK, route_vector, pick_vector


def make_jobs(n=300, seed=0):
    rng = np.random.default_rng(seed)
    jobs, t = [], 0.0
    for i in range(n):
        t += rng.exponential(60)
        d = rng.lognormal(6, 1)
        jobs.append(Job(i, t, d, cpu=rng.choice([2, 4, 8, 16]), gpu=rng.choice([0, 0.5, 1, 2, 8]),
                        mem=rng.uniform(4, 64), value=rng.lognormal(2, 1), deadline=t + d * rng.uniform(1.5, 4)))
    return jobs


CAPS = [[96, 2, 512], [96, 8, 512], [64, 2, 256], [96, 8, 512], [32, 2, 128]]


def run(seed_env=0, seed_pol=1):
    env = EventClusterEnv(CAPS)
    rng = np.random.default_rng(seed_pol)
    jobs = make_jobs(seed=seed_env)
    o = env.reset(jobs)
    total, steps = 0.0, 0
    while o is not None:
        assert o['mask'].any()
        a = int(rng.choice(np.flatnonzero(o['mask'])))
        for n in env.nodes:                                   # capacity never exceeded
            assert np.all(n.used <= n.cap + 1e-9)
        o, r, done, _ = env.step(a)
        total += r
        steps += 1
    return env, jobs, total, steps


def test_all_jobs_finish_and_capacity_holds():
    env, jobs, _, steps = run()
    fit_any = [j for j in jobs if any(j.cpu <= c[0] and j.gpu <= c[1] and j.mem <= c[2] for c in CAPS)]
    assert len(jobs) == len(fit_any)
    assert all(j.finish >= j.start >= j.arrival for j in jobs)
    assert steps == 2 * len(jobs)                             # one ROUTE + one PICK per job


def test_reward_sum_equals_job_rewards():
    env, jobs, total, _ = run()
    assert abs(total - sum(env.reward_fn(j) for j in jobs)) < 1e-6


def test_deterministic():
    assert run()[2] == run()[2]


def test_vector_sizes():
    env = EventClusterEnv(CAPS, queue_slots=8)
    o = env.reset(make_jobs(20))
    assert o['type'] == ROUTE and len(route_vector(o)) == 10 + 4 * 5 + 6
    o, *_ = env.step(int(np.flatnonzero(o['mask'])[0]))
    assert o['type'] == PICK and len(pick_vector(o, 5)) == 10 + 4 * 5 + 5 + 6 * 8


def test_subgoal_reaches_micro():
    env = EventClusterEnv(CAPS)
    o = env.reset(make_jobs(20))
    sg = np.zeros(12); sg[3] = sg[5] = sg[9] = 1.0
    n = int(np.flatnonzero(o['mask'])[0])
    o, *_ = env.step(n, subgoal=sg)
    assert o['type'] == PICK and o['node'] == n and np.array_equal(o['subgoal'], sg)


def test_credit_sums():
    from env.event_scheduler import Credit
    env = EventClusterEnv(CAPS)
    rng = np.random.default_rng(3)
    o = env.reset(make_jobs(200))
    macro, flat = [], []
    c = Credit()
    total = 0.0
    while o is not None:
        if o['type'] == ROUTE:
            macro.append(0.0); c.open('macro', macro, len(macro) - 1)
        flat.append(0.0); c.open('flat', flat, len(flat) - 1)
        o, r, d, _ = env.step(int(rng.choice(np.flatnonzero(o['mask']))))
        c.add(r); total += r
    assert abs(sum(flat) - total) < 1e-6 and abs(sum(macro) - total) < 1e-6
