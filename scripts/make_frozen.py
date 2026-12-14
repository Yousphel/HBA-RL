"""
make_frozen.py - write config/step2_frozen.json (supervisor's freeze step 3) before any Step 2 training.

Records D, why D is what it is, the SHA-256 of every file that fixes the experiment, and the reading
rules. Then: commit, tag step2-frozen, push branch and tag, send the tag and D to the supervisor.
    python scripts/make_frozen.py --D 4600000
"""
import argparse
import hashlib
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha(rel):
    return hashlib.sha256(open(os.path.join(ROOT, rel), 'rb').read()).hexdigest()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--D', type=int, required=True)
    a = ap.parse_args()
    t = json.load(open(os.path.join(ROOT, 'results', 'timing_s2', 'timings.json')))
    plan = json.load(open(os.path.join(ROOT, 'config', 'step2_sessions.json')))
    settings = json.load(open(os.path.join(ROOT, 'config', 'step2_settings.json')))
    assert settings['status'] == 'CONFIRMED' and plan['D'] == a.D
    budget_D = int(t['budget_days'] * 86400 * t['parallel_jobs'] /
                   sum(n * t['sec_per_decision'][ag][str(N)] for ag, N, n in t['runs']) // 10000 * 10000)
    slowest = max(v for x in t['sec_per_decision'].values() for v in x.values())
    files = ['config/step2_settings.json', 'config/step2_run_matrix.json', 'config/step2_sessions.json',
             'data/alibaba/workload_config.json', 'data/v1_value_quantiles.csv', 'results/timing_s2/timings.json',
             'env/event_scheduler.py', 'env/alibaba_env.py', 'agents/event_agents.py', 'baselines/event_heuristics.py',
             'scripts/train_event.py', 'scripts/eval_event_heuristics.py', 'data/make_alibaba_workload.py']
    frozen = {
        'D': a.D,
        'D_rule': ('Equal training decisions per run at every cluster size (supervisor D7). scripts/time_budget.py gives '
                   f'{budget_D:,} for 8 days with {t["parallel_jobs"]} parallel jobs (2 Kaggle notebooks x 4). Kaggle stops '
                   'a session at 12 h and a run cannot resume, so every run must fit one session: the slowest run '
                   f'({slowest * 1000:.2f} ms per decision, matched Flat PPO at 50 nodes) with a 25% margin and its '
                   f'evaluation must finish within 11 h. That caps D at {a.D:,}, which is used for every run.'),
        'D_budget_rule_value': budget_D,
        'longest_run_hours_estimate': round(a.D * slowest / 3600, 2),
        'sessions': len(plan['sessions']),
        'runs': sum(len(s['runs']) for s in plan['sessions']),
        'seeds': json.load(open(os.path.join(ROOT, 'config', 'step2_run_matrix.json')))['seeds'],
        'evaluation': '100 test windows (config/step2_settings.json), deterministic actions, same windows for all agents and heuristics',
        'reading_rules': {
            'primary_family': 'HBA-RL vs matched Flat PPO at 5, 20 and 50 nodes, load 0.7, V1: three Welch tests on '
                              'seed-mean profit, Holm over the three, plus TOST at +/-2% (supervisor 5.2)',
            'equivalence': 'diff% = (mean HBA-RL - mean matched Flat PPO) / mean matched Flat PPO x 100; equivalent if '
                           'the 90% CI of diff% lies inside -2 to +2 (TOST, alpha 0.05) (supervisor D1)',
            'outcome_classes': 'checked in order: hierarchy helps (HBA-RL above, Holm p < 0.05, 95% CI above 0); '
                               'hierarchy worse (matched Flat PPO above, Holm p < 0.05); equivalent (TOST); '
                               'inconclusive. A significant difference inside +/-2% is flagged, not reclassified (Step 1 rule)',
            'control_per_cell': 'random routing must be worse than both HBA-RL and matched Flat PPO (Holm p < 0.05 over '
                                'the two) in a cell for that cell to enter any family; otherwise the cell is descriptive '
                                'and the study does not stop (supervisor D8)',
            'secondary': 'loads 0.5/0.9, values V2/V3, ABL-3, unmatched Flat PPO at 5 nodes, heuristics: Holm within each '
                         'family; no claim rests on a secondary result alone (supervisor 5.2)',
            'no_changes': 'no setting, seed, arm or D changes after this tag; if compute runs late, report, do not cut '
                          'seeds or arms (supervisor section 2)'},
        'sha256': {f: sha(f) for f in files},
        'code_commit_before_freeze': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                                                    text=True).stdout.strip(),
    }
    json.dump(frozen, open(os.path.join(ROOT, 'config', 'step2_frozen.json'), 'w'), indent=1)
    print(f"D = {a.D:,} (budget rule {budget_D:,}); {frozen['runs']} runs in {frozen['sessions']} sessions; "
          f"longest run about {frozen['longest_run_hours_estimate']} h")
