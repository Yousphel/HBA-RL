"""
run_step2.py - run one planned Kaggle session of the frozen Step 2 run matrix.

    SESSION=7 GITHUB_TOKEN=... python scripts/run_step2.py

Reads config/step2_frozen.json (D) and config/step2_sessions.json (which runs belong to which session and
worker). Each of the 4 workers runs its own queue back to back. Session 1 also evaluates the eight
heuristics in every cell first. After each finished run its small result files are pushed to the branch
step2-results (scripts/push_results.py), so nothing depends on the session output surviving.
A run whose eval_summary.json already exists on step2-results is skipped.
"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import push_results  # noqa: E402

FROZEN = json.load(open(os.path.join(ROOT, 'config', 'step2_frozen.json')))
PLAN = json.load(open(os.path.join(ROOT, 'config', 'step2_sessions.json')))
SESSION = int(os.environ['SESSION'])
ENV = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
T0 = time.time()


def cell(r):
    return f"N{r['nodes']}_L{r['load']}_{r['value']}"


def done_remotely(r):
    push_results._ensure_clone()
    push_results._git('pull', '-q', '--rebase', 'origin', 'step2-results', check=False)
    return os.path.exists(os.path.join(push_results.CLONE, 'results', 'runs_s2', cell(r), r['agent'], f"seed{r['seed']}",
                                       'eval_summary.json'))


def run_one(r):
    name = f"{cell(r)} {r['agent']} seed {r['seed']}"
    with push_results.LOCK:
        skip = done_remotely(r)
    if skip:
        return f'skipped (already on step2-results): {name}', 0
    cmd = [sys.executable, 'scripts/train_event.py', '--agent', r['agent'], '--nodes', str(r['nodes']),
           '--load', str(r['load']), '--value', r['value'], '--seed', str(r['seed']), '--decisions', str(FROZEN['D'])]
    os.makedirs(os.path.join(ROOT, 'results', 'jobs_s2'), exist_ok=True)
    t0 = time.time()
    with open(os.path.join(ROOT, 'results', 'jobs_s2', f"{cell(r)}_{r['agent']}_seed{r['seed']}.txt"), 'a') as log:
        rc = subprocess.run(cmd, cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc == 0:
        rd = f"results/runs_s2/{cell(r)}/{r['agent']}/seed{r['seed']}"
        push_results.push([f"results/logs_s2/eval_{cell(r)}_{r['agent']}_seed{r['seed']}.csv",
                           f'{rd}/run_config.json', f'{rd}/eval_summary.json'], f'Step 2 result: {name}')
    return f"[{(time.time() - t0) / 3600:.2f} h] {name}" + ('' if rc == 0 else f'  FAILED rc={rc}'), rc


def worker(queue):
    out = []
    for r in queue:
        msg, rc = run_one(r)
        print(f'{(time.time() - T0) / 3600:5.2f} h  {msg}', flush=True)
        out.append((msg, rc))
    return out


if __name__ == '__main__':
    s = next(x for x in PLAN['sessions'] if x['session'] == SESSION)
    assert PLAN['D'] == FROZEN['D'], 'session plan and frozen D differ'
    print(f"session {SESSION}: {len(s['runs'])} runs, estimate {s['est_hours']} h, D = {FROZEN['D']:,}", flush=True)
    heur_done = False
    if s['heuristics']:
        with push_results.LOCK:
            push_results._ensure_clone()
            push_results._git('pull', '-q', '--rebase', 'origin', 'step2-results', check=False)
            d = os.path.join(push_results.CLONE, 'results', 'logs_s2')
            n = len([f for f in os.listdir(d) if f.endswith('_seed0.csv')]) if os.path.isdir(d) else 0
        heur_done = n >= 56
        if heur_done:
            print(f'heuristics already on step2-results ({n} files): skipped', flush=True)
    if s['heuristics'] and not heur_done:
        for c in json.load(open(os.path.join(ROOT, 'config', 'step2_run_matrix.json')))['cells']:
            subprocess.run([sys.executable, 'scripts/eval_event_heuristics.py', '--nodes', str(c['nodes']), '--load',
                            str(c['load']), '--value', c['value']], cwd=ROOT, env=ENV, check=True,
                           stdout=subprocess.DEVNULL)
        files = sorted(os.path.relpath(os.path.join(dp, f), ROOT) for dp, _, fs in
                       os.walk(os.path.join(ROOT, 'results', 'logs_s2')) for f in fs)
        push_results.push(files, 'Step 2 heuristics, all cells')
        print(f'{(time.time() - T0) / 3600:5.2f} h  heuristics: {len(files)} files pushed', flush=True)
    queues = {}
    for r in s['runs']:
        queues.setdefault(r['worker'], []).append(r)
    with cf.ThreadPoolExecutor(len(queues)) as ex:
        res = [m for q in ex.map(worker, queues.values()) for m in q]
    failed = [m for m, rc in res if rc]
    print('FAILED:\n  ' + '\n  '.join(failed) if failed else f'Session {SESSION} finished: all runs done.')
