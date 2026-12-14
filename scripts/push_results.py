"""
push_results.py - copy finished Step 2 result files to the branch step2-results on GitHub and push.

Only small files go: evaluation logs (results/logs_s2/eval_*.csv) and each run's run_config.json and
eval_summary.json. Models and training curves stay in the Kaggle session output. The token is read from
the GITHUB_TOKEN environment variable and sent as a header; it is never written to disk or printed.
Pushes retry with a rebase, so two notebooks can push at the same time.
"""
import base64
import os
import shutil
import subprocess
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = 'https://github.com/Yousphel/HBA-RL.git'
CLONE = os.path.join(os.path.dirname(ROOT), 'step2-results')
LOCK = threading.Lock()


def _git(*args, check=True):
    tok = os.environ['GITHUB_TOKEN']
    hdr = 'Authorization: Basic ' + base64.b64encode(f'Yousphel:{tok}'.encode()).decode()
    r = subprocess.run(['git', '-c', f'http.extraHeader={hdr}', *args], cwd=CLONE if os.path.isdir(CLONE) else None,
                       capture_output=True, text=True)
    out = (r.stdout + r.stderr).replace(tok, '***').replace(hdr, '***')
    if check and r.returncode:
        raise RuntimeError(f'git {args[0]} failed: {out}')
    return r.returncode, out


def _ensure_clone():
    if os.path.isdir(os.path.join(CLONE, '.git')):
        return
    rc, _ = _git('clone', '-q', '--depth', '1', '-b', 'step2-results', URL, CLONE, check=False)
    if rc:                                         # first push ever: start the branch from the frozen tag
        _git('clone', '-q', '--depth', '1', '-b', 'step2-frozen', URL, CLONE)
        _git('checkout', '-q', '-b', 'step2-results')


def push(rel_paths, message):
    """rel_paths: paths relative to the repository root (results/...)."""
    with LOCK:
        _ensure_clone()
        for rp in rel_paths:
            dst = os.path.join(CLONE, rp)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(ROOT, rp), dst)
        _git('add', '-f', *rel_paths)
        rc, _ = _git('-c', 'user.name=Yusif El-Alawa', '-c', 'user.email=100962799+Yousphel@users.noreply.github.com',
                     'commit', '-q', '-m', message, check=False)
        for attempt in range(8):
            rc, out = _git('push', '-q', 'origin', 'HEAD:step2-results', check=False)
            if rc == 0:
                return True
            _git('pull', '-q', '--rebase', 'origin', 'step2-results', check=False)
            time.sleep(5 * (attempt + 1))
        print(f'PUSH FAILED (files stay in the session output): {message}\n{out}', flush=True)
        return False
