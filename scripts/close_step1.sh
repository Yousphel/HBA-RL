#!/usr/bin/env bash
# Step 1 close-out. Run from the repository root:  bash scripts/close_step1.sh
# Writes logs/step1_closeout.txt. Send that file to the supervisor.
set -u
mkdir -p logs
OUT=logs/step1_closeout.txt
{
  echo "== Step 1 close-out =="
  echo "date (UTC): $(date -u +%F' '%T)"
  echo "commit    : $(git rev-parse HEAD)"
  echo "clean tree: $(git status --porcelain | wc -l) uncommitted files (must be 0)"
  echo
  echo "== 1. Wiring tests =="
  python -m pytest tests/test_wiring.py -q 2>&1 | tail -20
  echo "exit code: ${PIPESTATUS[0]}"
  echo
  echo "== 2. Allocation option (read from the code) =="
  grep -n "action_dim" agents/hrl_agent.py | head -5
  grep -n "gauss_dim" agents/flat_ppo.py | head -5
  grep -n "resource_alloc *=" env/hrl_scheduler_simulation.py | head -5
  python - <<'PY'
import re
h = open('agents/hrl_agent.py').read(); f = open('agents/flat_ppo.py').read(); e = open('env/hrl_scheduler_simulation.py').read()
micro1 = re.search(r'class LocalResourceAllocator.*?action_dim: int = (\d)', h, re.S)
micro1 = micro1 and micro1.group(1) == '1'
gauss1 = bool(re.search(r'gauss_dim = 1', f))
fixed = bool(re.search(r'resource_alloc = 1\.0', e))
if micro1 and gauss1 and fixed: opt = 'A (allocation output removed from all agents, allocation fixed at 1.0)'
elif not fixed: opt = 'B (allocation re-enabled in the environment)'
else: opt = 'NEITHER: allocation output still present but ignored by the environment'
print('Detected allocation option:', opt)
PY
  echo
  echo "== 3. Criteo equivalence (margin 2%) =="
  python scripts/tost_ci.py --csv outputs/step1_per_seed.csv --dataset criteo --a hba_rl --b flat_matched
} 2>&1 | tee "$OUT"
echo "Saved to $OUT"
