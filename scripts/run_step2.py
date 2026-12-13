"""
run_step2.py - parallel runner for the Step 2 run matrix (config/step2_run_matrix.json).

    D=400000 CELLS="N20_L0.7_v1 N50_L0.7_v1" SEEDS="7 42 123 456 11" WORKERS=4 python scripts/run_step2.py

D = training decisions per run (from scripts/time_budget.py, frozen in config/step2_frozen.json).
CELLS and SEEDS select a part of the matrix, so several Kaggle sessions can share it; empty = all.
Finished runs are skipped, so a stopped session can be restarted with the same settings.
Primary arms (HBA-RL, matched Flat PPO, random routing) are queued before the others.
"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = json.load(open(os.path.join(ROOT, 'config', 'step2_run_matrix.json')))
D = int(os.environ['D'])
CELLS = os.environ.get('CELLS', '').split()
SEEDS = [int(s) for s in os.environ.get('SEEDS', ' '.join(map(str, M['seeds']))).split()]
WORKERS = int(os.environ.get('WORKERS', os.cpu_count() or 1))
ENV = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
ORDER = {'hba_rl': 0, 'flat_matched': 1, 'random_routing': 2, 'abl3': 3, 'flat_unmatched': 4}


def cell_name(c):
    return f"N{c['nodes']}_L{c['load']}_{c['value']}"


def job(c, ag, s):
    cmd = [sys.executable, 'scripts/train_event.py', '--agent', ag, '--nodes', str(c['nodes']), '--load', str(c['load']),
           '--value', c['value'], '--seed', str(s), '--decisions', str(D)]
    os.makedirs(os.path.join(ROOT, 'results', 'jobs_s2'), exist_ok=True)
    t0 = time.time()
    with open(os.path.join(ROOT, 'results', 'jobs_s2', f'{cell_name(c)}_{ag}_seed{s}.txt'), 'a') as log:
        rc = subprocess.run(cmd, cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT).returncode
    return f'[{int(time.time() - t0)} s] {cell_name(c)} {ag} seed {s}' + ('' if rc == 0 else f'  FAILED rc={rc}'), rc


if __name__ == '__main__':
    cells = [c for c in M['cells'] if not CELLS or cell_name(c) in CELLS]
    q = sorted([(ORDER[ag], c, ag, s) for c in cells for ag in c['agents'] for s in SEEDS], key=lambda x: x[0])
    print(f'{len(q)} runs, {WORKERS} workers, D = {D:,}', flush=True)
    failed, t0 = [], time.time()
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(job, c, ag, s) for _, c, ag, s in q]
        for i, f in enumerate(cf.as_completed(futs), 1):
            msg, rc = f.result()
            print(f'{i}/{len(q)} {msg}  (elapsed {int((time.time() - t0) / 60)} min)', flush=True)
            if rc:
                failed.append(msg)
    print('FAILED:\n  ' + '\n  '.join(failed) if failed else 'All runs finished.')
