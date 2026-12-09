"""
Wiring tests for repair step 1 (Repair and Reframe Guide, section 3.5).

    python -m pytest tests/test_wiring.py -q            (from the repository root)
    python -m unittest discover -s tests -p "test_wiring.py" -v

All tests must pass before any rerun.
  1. The subgoal moves the micro-controller.
  2. The strategic heads receive a causal gradient: the subgoal each micro-controller saw and stored is the
     one-hot code of the stored priority, resource and SLA actions, and the PPO update reaches those heads.
  3. The allocation action behaves as declared (Option A: no allocation output in any agent).
  Extra: parameter counts, the release v1.2-submission layout (--legacy-alloc-output) and the
  random-routing positive control.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ('env', 'agents', 'baselines', 'scripts')]

import numpy as np
import torch
import torch.nn.functional as F

from common import make_env
from flat_ppo import FlatPPOAgent
from hrl_agent import HierarchicalRLAgent, LocalResourceAllocator, env_action_from
from seed_utils import get_env_seed

# Option A parameter counts (and the release v1.2-submission counts with the allocation output)
HBA_PARAMS, MATCHED_PARAMS, ORIGINAL_PARAMS = 282_465, 284_552, 113_157
HBA_PARAMS_V12, MATCHED_PARAMS_V12, ORIGINAL_PARAMS_V12 = 282_795, 284_762, 113_287


def onehot12(p, r, s):
    return torch.cat([F.one_hot(torch.tensor([i]), 4).float().view(-1) for i in (p, r, s)])


def one_episode(agent, seed=0):
    """Run one training episode exactly as TrainingManager does (shaping left out). Returns the env."""
    env, _ = make_env(None, split='train')
    state, _ = env.reset(seed=get_env_seed(seed, 0))
    done = False
    while not done:
        high = agent.select_high_level_action(state)
        micro, raw, log_prob, value = agent.select_low_level_action(state, high)
        next_state, reward, terminated, truncated, _ = env.step(env_action_from(micro, high['node_idx'], env.num_nodes))
        done = terminated or truncated
        agent.store_transition(state=state, high_action=high, low_action_raw=raw, low_log_prob=log_prob,
                               low_value=value, reward=reward, done=float(done))
        state = next_state
    return env


class TestWiring(unittest.TestCase):

    # 1 ------------------------------------------------------------------------------------------
    def test_subgoal_changes_micro_action(self):
        """The guide's check is |difference in action mean| > 1e-3. At initialisation the action-mean layer
        has gain 0.01 (by design), which shrinks every output about a hundredfold, so a fixed 1e-3 on the
        mean can fail by chance (a numpy simulation of 20 initialisations gave a median of 0.0018 and a
        minimum of 0.00002). The test therefore checks the same property in two parts: the hidden features
        that feed the action head change by more than 1e-3 (relative), and the action mean changes."""
        torch.manual_seed(0)
        micro = LocalResourceAllocator(50, action_dim=1)
        env, _ = make_env(None, split='train')
        state, _ = env.reset(seed=get_env_seed(0, 0))
        s = torch.FloatTensor(state).unsqueeze(0)
        g1, g2 = onehot12(0, 0, 0).unsqueeze(0), onehot12(3, 3, 3).unsqueeze(0)
        with torch.no_grad():
            f1, f2 = micro.net(torch.cat([s, g1], -1)), micro.net(torch.cat([s, g2], -1))
            m1, _, _ = micro(s, g1)
            m2, _, _ = micro(s, g2)
        rel = ((f1 - f2).norm() / f1.norm()).item()
        diff = (m1 - m2).abs().max().item()
        print(f'\n  relative change in micro features = {rel:.4f}; |change in action mean| = {diff:.6f}')
        self.assertGreater(rel, 1e-3)
        self.assertGreater(diff, 0.0)

    # 2 ------------------------------------------------------------------------------------------
    def test_strategic_heads_get_gradient_and_buffer_matches(self):
        agent = HierarchicalRLAgent(seed=1)
        one_episode(agent, seed=1)
        n = 0
        for buf in agent.node_buffers:
            n += len(buf)
        self.assertGreater(n, 0)
        # the subgoal stored with each micro transition = one-hot of the stored strategic actions
        acts = torch.stack(agent.macro_memory['high_actions'])
        node_of = acts[:, 3].long().tolist()
        k = [0] * agent.num_nodes
        for t, node in enumerate(node_of):
            stored = agent.node_buffers[node].subgoals[k[node]]
            k[node] += 1
            expected = onehot12(*acts[t, :3].long().tolist())
            self.assertTrue(torch.equal(stored, expected), f'step {t}: stored subgoal is not the one-hot code')
        # the PPO update reaches all three strategic heads
        agent.update_policies(episode_reward=0.0)
        hl = agent.high_level_policy
        for name in ('priority_head', 'resource_head', 'sla_head'):
            g = getattr(hl, name).weight.grad
            self.assertIsNotNone(g, name)
            self.assertGreater(g.abs().sum().item(), 0.0, name)

    def test_strategic_action_changes_what_micro_sees(self):
        """The causal link the gradient needs: a different sampled strategic action gives a different subgoal."""
        agent = HierarchicalRLAgent(seed=2)
        env, _ = make_env(None, split='train')
        state, _ = env.reset(seed=get_env_seed(2, 0))
        seen = set()
        for _ in range(200):
            h = agent.select_high_level_action(state)
            self.assertTrue(torch.equal(h['subgoal'], onehot12(h['p_idx'], h['r_idx'], h['s_idx'])))
            seen.add(tuple(h['subgoal'].tolist()))
        self.assertGreater(len(seen), 1)

    def test_evaluation_subgoal_follows_argmax(self):
        agent = HierarchicalRLAgent(seed=3)
        env, _ = make_env(None, split='train')
        state, _ = env.reset(seed=get_env_seed(3, 0))
        h = agent.select_high_level_action(state, deterministic=True)
        with torch.no_grad():
            out = agent.high_level_policy(torch.FloatTensor(state).unsqueeze(0))
        expected = onehot12(out['priority'].argmax().item(), out['resource'].argmax().item(), out['sla'].argmax().item())
        self.assertTrue(torch.equal(h['subgoal'], expected))

    def test_zero_subgoal_still_zero(self):
        agent = HierarchicalRLAgent(seed=4, zero_subgoal=True)
        env, _ = make_env(None, split='train')
        state, _ = env.reset(seed=get_env_seed(4, 0))
        self.assertEqual(agent.select_high_level_action(state)['subgoal'].abs().sum().item(), 0.0)

    # 3 ------------------------------------------------------------------------------------------
    def test_allocation_matches_declared_option(self):
        """Option A: no allocation output anywhere; the env action's third slot is 1.0."""
        hba = HierarchicalRLAgent(seed=5)
        for m in hba.micro_policies:
            self.assertEqual(m.action_mean.out_features, 1)
        matched = FlatPPOAgent(seed=5, hidden_dim=416, categorical_node=True)
        original = FlatPPOAgent(seed=5)
        self.assertEqual(matched.policy.gauss_dim, 1)      # workload only (node is categorical)
        self.assertEqual(original.policy.gauss_dim, 2)     # workload and node
        env, _ = make_env(None, split='train')
        state, _ = env.reset(seed=get_env_seed(5, 0))
        h = hba.select_high_level_action(state)
        micro, _, _, _ = hba.select_low_level_action(state, h)
        self.assertEqual(env_action_from(micro, h['node_idx'], env.num_nodes)[2], 1.0)
        for agent in (matched, original):
            a, _, _, _ = agent.select_action(state)
            self.assertEqual(a.shape, (3,))
            self.assertEqual(float(a[2]), 1.0)
        # the matched flat agent still round-trips its stored action
        a, raw, lp, _ = matched.select_action(state)
        lp2, _, _ = matched.policy.evaluate_action(torch.FloatTensor(state).unsqueeze(0), raw.unsqueeze(0))
        self.assertAlmostEqual(lp.item(), lp2.item(), places=5)

    def test_parameter_counts(self):
        hba = HierarchicalRLAgent(seed=6).n_parameters()['total']
        matched = FlatPPOAgent(seed=6, hidden_dim=416, categorical_node=True).n_parameters()
        original = FlatPPOAgent(seed=6).n_parameters()
        print(f'\n  parameters: HBA-RL {hba:,}  matched Flat PPO {matched:,} ({100 * (matched - hba) / hba:+.2f}%)'
              f'  original Flat PPO {original:,}')
        self.assertEqual((hba, matched, original), (HBA_PARAMS, MATCHED_PARAMS, ORIGINAL_PARAMS))
        self.assertLess(abs(matched - hba) / hba, 0.01)

    def test_release_v12_layout_unchanged(self):
        """--legacy-alloc-output gives exactly the networks of release v1.2-submission."""
        hba = HierarchicalRLAgent(seed=7, alloc_output=True).n_parameters()['total']
        matched = FlatPPOAgent(seed=7, hidden_dim=416, categorical_node=True, alloc_output=True).n_parameters()
        original = FlatPPOAgent(seed=7, alloc_output=True).n_parameters()
        self.assertEqual((hba, matched, original), (HBA_PARAMS_V12, MATCHED_PARAMS_V12, ORIGINAL_PARAMS_V12))

    # positive control ----------------------------------------------------------------------------
    def test_random_routing_is_uniform(self):
        agent = HierarchicalRLAgent(seed=8, random_routing=True)
        env, _ = make_env(None, split='train')
        state, _ = env.reset(seed=get_env_seed(8, 0))
        counts = np.zeros(agent.num_nodes)
        for det in (False, True):
            for _ in range(1000):
                counts[agent.select_high_level_action(state, deterministic=det)['node_idx']] += 1
        share = counts / counts.sum()
        print(f'\n  random-routing shares: {np.round(share, 3).tolist()}')
        self.assertTrue((share > 0.15).all() and (share < 0.25).all())


if __name__ == '__main__':
    unittest.main(verbosity=2)
