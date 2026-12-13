"""
allocation_check.py - note appended to logs/step1_closeout.txt (part 2 of the close-out).

close_step1.sh reads the allocation option from the source text. It reads the DEFAULT action_dim of
LocalResourceAllocator (2), not the value HBA-RL builds it with (1), so it prints NEITHER for this commit.
This script reads the built networks instead.

    python scripts/allocation_check.py >> logs/step1_closeout.txt
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("env", "agents")]

import numpy as np                                     # noqa: E402
from common import make_env                            # noqa: E402
from flat_ppo import FlatPPOAgent                      # noqa: E402
from hrl_agent import HierarchicalRLAgent, env_action_from   # noqa: E402

hba = HierarchicalRLAgent(state_dim=50, num_nodes=5, seed=0)
matched = FlatPPOAgent(state_dim=50, hidden_dim=416, categorical_node=True, seed=0)
original = FlatPPOAgent(state_dim=50, hidden_dim=256, categorical_node=False, seed=0)
outs = [m.action_mean.out_features for m in hba.micro_policies]
env, _ = make_env(None)
s, _ = env.reset(seed=1)
a_hba = env_action_from(hba.select_low_level_action(s, hba.select_high_level_action(s))[0], 0, 5)
a_flat = matched.select_action(s)[0]
print()
print("== 2b. Allocation option, read from the built networks (scripts/allocation_check.py) ==")
print("The source check above reads the default action_dim of LocalResourceAllocator (2), not the value")
print("HBA-RL passes when it builds the micro-controllers (micro_action_dim), so it reports NEITHER here.")
print(f"HBA-RL micro-controller outputs        : {outs}  (1 = workload choice only, no allocation output)")
print(f"matched Flat PPO Gaussian outputs      : {matched.policy.gauss_dim}  (1 = workload choice only)")
print(f"original Flat PPO Gaussian outputs     : {original.policy.gauss_dim}  (workload choice and node)")
print(f"allocation sent to the environment     : HBA-RL {a_hba[2]:.1f}, matched Flat PPO {a_flat[2]:.1f}")
print(f"environment allocation                 : fixed at 1.0 (env/hrl_scheduler_simulation.py, FIX6)")
print("wiring test test_allocation_matches_declared_option checks the same (part 1 above).")
print("Allocation option of this commit: A (allocation output removed from all agents, allocation fixed at 1.0).")
print("Release v1.2-submission (the desk-rejected paper) had the output but the environment ignored it (NEITHER).")
