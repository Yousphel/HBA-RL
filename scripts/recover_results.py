"""
recover_results.py - push finished Step 2 runs that a session could not push (PUSH FAILED).

    GITHUB_TOKEN=... python scripts/recover_results.py /kaggle/input/<session notebook output>/HBA-RL

Looks in <folder>/results/runs_s2 for runs with eval_summary.json, and pushes each one (its evaluation
log, run_config.json and eval_summary.json) to step2-results unless the same files are already there.
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import push_results  # noqa: E402

if __name__ == '__main__':
    src = sys.argv[1]
    found = sorted(glob.glob(os.path.join(src, 'results', 'runs_s2', '*', '*', '*', 'eval_summary.json')))
    print(f'{len(found)} finished runs in {src}')
    pushed = 0
    for f in found:
        rd = os.path.relpath(os.path.dirname(f), src)
        cell, agent, seed = rd.split(os.sep)[-3:]
        files = [f'results/logs_s2/eval_{cell}_{agent}_{seed}.csv', f'{rd}/run_config.json', f'{rd}/eval_summary.json']
        missing = [x for x in files if not os.path.exists(os.path.join(src, x))]
        if missing:
            print(f'  incomplete, skipped: {rd} (missing {missing})')
            continue
        push_results.sync()
        on_branch = all(os.path.exists(os.path.join(push_results.CLONE, x)) for x in files)
        if on_branch:
            continue
        ok = push_results.push(files, f"Step 2 result (recovered): {cell} {agent} {seed.replace('seed', 'seed ')}", src_root=src)
        print(f"  {'pushed' if ok else 'FAILED'}: {cell} {agent} {seed}")
        pushed += ok
    print(f'recovered {pushed} runs')
