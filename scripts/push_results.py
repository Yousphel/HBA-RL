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
    _git('config', 'user.name', 'Yusif El-Alawa')  # the session notebooks set no git identity
    _git('config', 'user.email', '100962799+Yousphel@users.noreply.github.com')


def sync():
    """Make the local clone equal to the remote branch (no merge or rebase, so nothing can conflict)."""
    _ensure_clone()
    rc, _ = _git('fetch', '-q', '--depth', '1', 'origin', 'step2-results', check=False)
    if rc == 0:
        _git('reset', '-q', '--hard', 'FETCH_HEAD')


def push(rel_paths, message, src_root=None):
    """rel_paths: paths relative to the repository root (results/...). src_root: where to copy them from
    (default: this repository). Each attempt starts from the remote branch, adds the files and pushes."""
    src_root = src_root or ROOT
    with LOCK:
        out = ''
        for attempt in range(10):
            sync()
            for rp in rel_paths:
                dst = os.path.join(CLONE, rp)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(os.path.join(src_root, rp), dst)
            _git('add', '-f', *rel_paths)
            rc, st = _git('status', '--porcelain', check=False)
            if not st.strip():
                return True                        # identical files are already on the branch
            _git('commit', '-q', '-m', message)
            rc, out = _git('push', '-q', 'origin', 'HEAD:step2-results', check=False)
            if rc == 0:
                return True
            time.sleep(5 * (attempt + 1))
        print(f'PUSH FAILED (files stay in the session output): {message}\n{out}', flush=True)
        return False
