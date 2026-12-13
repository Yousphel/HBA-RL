"""
Wiring tests for the Step 2 agents on the event simulator (supervisor's guide, build step 6). Needs torch.
    python -m pytest tests/test_event_agents.py -q -s

  1. parameter-count formulas = torch counts; matched Flat PPO within 0.5% of HBA-RL at 5, 20, 50 nodes
  2. the subgoal HBA-RL sends at ROUTE is the subgoal the micro policy of that node sees at PICK
  3. ABL-3 sends zeros, and the micro policies see zeros
  4. a different subgoal changes the micro policy's output (the subgoal path is live)
  5. every agent plays full episodes at 5 and 20 nodes; masked actions never reach the simulator
     (the simulator asserts this), at training and at evaluation
  6. Flat PPO: the credited rewards sum to the episode profit
  7. one PPO update runs for every agent and changes its parameters
  8. random routing spreads jobs over the allowed nodes
"""
import numpy as np
import pytest
import torch

from agents.event_agents import (AGENTS, SUBGOAL_DIM, dims, flat_params, hba_params, make_agent, matched_width,
                                 n_params)
from env.alibaba_env import ProfitReward, episode_metrics
from env.event_scheduler import PICK, ROUTE, Credit, EventClusterEnv, Job, pick_vector

BASE = [[96, 8, 512], [64, 2, 512], [96, 2, 512], [96, 8, 384], [64, 2, 512]]


def caps(N):
    return [BASE[i % len(BASE)] for i in range(N)]


def jobs(n=120, seed=0):
    rng = np.random.default_rng(seed)
    out, t = [], 0.0
    for i in range(n):
        t += rng.exponential(20)
        d = rng.lognormal(6, 1)
        v = rng.lognormal(4, 1)
        out.append(Job(i, t, d, cpu=float(rng.choice([2, 4, 8])), gpu=float(rng.choice([0, 0.5, 1, 2])),
                       mem=float(rng.uniform(4, 64)), value=v, deadline=t + d * rng.uniform(1.5, 4.0), penalty=0.2 * v))
    return out


def make_env(N):
    r = ProfitReward([2.5 if c[1] >= 4 else 0.75 for c in caps(N)])
    return EventClusterEnv(caps(N), reward_fn=r, expire_fn=r.expire), r


def play(env, agent, js, credit=None, deterministic=False, hook=None):
    o = env.reset(js)
    while o is not None:
        a, sg = agent.act(o, credit=credit, deterministic=deterministic)
        if hook:
            hook(o, a, sg)
        o, r, _, _ = env.step(a, subgoal=sg)
        if credit is not None:
            credit.add(r)
    if credit is not None:
        agent.end_episode()


@pytest.mark.parametrize('N', [5, 20, 50])
def test_parameter_counts(N):
    hba = make_agent('hba_rl', N)
    assert hba.n_parameters() == hba_params(N)
    w = matched_width(N)
    flat = make_agent('flat_matched', N)
    assert flat.hidden == w and flat.n_parameters() == flat_params(N, w)
    assert make_agent('flat_unmatched', N).n_parameters() == flat_params(N, 256)
    gap = (flat.n_parameters() - hba.n_parameters()) / hba.n_parameters()
    print(f'\n  N={N}: HBA-RL {hba.n_parameters():,}  matched width {w} -> {flat.n_parameters():,} ({100 * gap:+.2f}%)', end='')
    assert abs(gap) < 0.005


def test_subgoal_sent_at_route_is_seen_at_pick():
    env, _ = make_env(5)
    agent = make_agent('hba_rl', 5, seed=1)
    last, checked = {}, [0]

    def hook(o, a, sg):
        if o['type'] == ROUTE:
            assert sg.shape == (SUBGOAL_DIM,) and sg.sum() == 3 and all(sg[4 * k:4 * k + 4].sum() == 1 for k in range(3))
            last[a] = sg.copy()
        else:
            n = o['node']
            assert np.array_equal(o['subgoal'], last[n])
            checked[0] += 1
    play(env, agent, jobs(), credit=Credit(), hook=hook)
    assert checked[0] > 50


def test_abl3_sends_zeros():
    env, _ = make_env(5)
    agent = make_agent('abl3', 5, seed=1)
    seen = []

    def hook(o, a, sg):
        if o['type'] == ROUTE:
            assert not sg.any()
        else:
            seen.append(o['subgoal'].copy())
    play(env, agent, jobs(), credit=Credit(), hook=hook)
    assert seen and not np.any(seen)


def test_subgoal_changes_micro_output():
    agent = make_agent('hba_rl', 5, seed=2)
    _, P, _ = dims(5, 8)
    x = torch.randn(64, P)
    g1 = torch.zeros(64, SUBGOAL_DIM)
    g1[:, [0, 4, 8]] = 1.0
    g2 = torch.zeros(64, SUBGOAL_DIM)
    g2[:, [3, 7, 11]] = 1.0
    net = agent.micro[0]
    f1 = net.net(torch.cat([x, g1], 1))
    f2 = net.net(torch.cat([x, g2], 1))
    l1, _ = net(torch.cat([x, g1], 1))
    l2, _ = net(torch.cat([x, g2], 1))
    rel = ((f1 - f2).norm() / f1.norm()).item()
    print(f'\n  relative change in micro features = {rel:.4f}; |change in logits| = {(l1 - l2).abs().mean():.6f}', end='')
    assert rel > 1e-3 and (l1 - l2).abs().mean().item() > 0


@pytest.mark.parametrize('name', AGENTS)
@pytest.mark.parametrize('N', [5, 20])
def test_agents_play_full_episodes(name, N):
    env, _ = make_env(N)
    agent = make_agent(name, N, seed=3)
    play(env, agent, jobs(20 * N), credit=Credit())
    play(env, agent, jobs(20 * N, seed=1), deterministic=True)


def test_flat_credit_sums_to_profit():
    env, r = make_env(5)
    agent = make_agent('flat_matched', 5, seed=4)
    play(env, agent, jobs(), credit=Credit())
    assert abs(sum(agent.buf.rewards) - episode_metrics(env, r)['profit']) < 1e-6


@pytest.mark.parametrize('name', AGENTS)
def test_update_changes_parameters(name):
    env, _ = make_env(5)
    agent = make_agent(name, 5, seed=5, total_updates=10)
    before = [p.detach().clone() for p in (agent.macro.parameters() if hasattr(agent, 'macro') else agent.net.parameters())]
    for s in range(3):
        play(env, agent, jobs(seed=s), credit=Credit())
    agent.update()
    after = list(agent.macro.parameters() if hasattr(agent, 'macro') else agent.net.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after))
    if hasattr(agent, 'micro'):
        assert all(len(b) == 0 for b in agent.micro_buf) and len(agent.macro_buf) == 0


def test_random_routing_spreads_jobs():
    env, _ = make_env(5)
    agent = make_agent('random_routing', 5, seed=6)
    counts = np.zeros(5)

    def hook(o, a, sg):
        if o['type'] == ROUTE:
            counts[a] += 1
    play(env, agent, jobs(600), deterministic=True, hook=hook)
    share = counts / counts.sum()
    print(f'\n  random-routing shares: {np.round(share, 3).tolist()}', end='')
    assert (share > 0.1).all()
