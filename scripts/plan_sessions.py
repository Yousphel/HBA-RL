"""
plan_sessions.py - split the frozen Step 2 run matrix into Kaggle sessions that each finish in time.

Each session runs `workers` jobs at once and must finish within `max_hours` (Kaggle stops a session at
12 h). Run length = training decisions D x seconds per decision (timing runs, timings.json) x `margin`,
plus evaluation (100 windows, deterministic). Runs are packed first-fit decreasing into worker slots of max_hours, four slots per session
(the session runner gives each worker its own queue, so a worker never waits on another). Heuristics go in session 1.

    python scripts/plan_sessions.py --timings timings.json --D 5000000 --workers 4 --max-hours 11 --margin 1.25
writes config/step2_sessions.json
"""
import argparse
import heapq
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--timings', default=os.path.join(ROOT, 'timings.json'))
    ap.add_argument('--matrix', default=os.path.join(ROOT, 'config', 'step2_run_matrix.json'))
    ap.add_argument('--D', type=int, required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--max-hours', type=float, default=11.0)
    ap.add_argument('--margin', type=float, default=1.25)
    ap.add_argument('--out', default=os.path.join(ROOT, 'config', 'step2_sessions.json'))
    a = ap.parse_args()
    t, m = json.load(open(a.timings)), json.load(open(a.matrix))
    runs = []
    for c in m['cells']:
        N = str(c['nodes'])
        dpe = t['decisions_per_episode'][N]
        for ag in c['agents']:
            spd = t['sec_per_decision'][ag][N]
            hours = (a.D * spd + 100 * dpe * spd * 0.5) * a.margin / 3600      # training + evaluation
            for s in m['seeds']:
                runs.append(dict(nodes=c['nodes'], load=c['load'], value=c['value'], agent=ag, seed=s,
                                 est_hours=round(hours, 2)))
    assert max(r['est_hours'] for r in runs) <= a.max_hours, 'a single run does not fit one session: lower D'
    # first-fit decreasing: each worker of each session holds runs back to back up to max_hours
    runs.sort(key=lambda r: -r['est_hours'])
    bins = []                                       # one bin = one worker slot of one session
    for r in runs:
        for bn in bins:
            if bn['hours'] + r['est_hours'] <= a.max_hours:
                bn['hours'] += r['est_hours']
                bn['runs'].append(r)
                break
        else:
            bins.append({'hours': r['est_hours'], 'runs': [r]})
    bins.sort(key=lambda bn: -bn['hours'])
    sessions = [{'workers': [bn['hours'] for bn in bins[i:i + a.workers]],
                 'runs': [dict(r, worker=k) for k, bn in enumerate(bins[i:i + a.workers]) for r in bn['runs']]}
                for i in range(0, len(bins), a.workers)]
    out = {'D': a.D, 'workers': a.workers, 'max_hours': a.max_hours, 'margin': a.margin,
           'sessions': [{'session': i + 1, 'est_hours': round(max(s['workers']), 2), 'heuristics': i == 0,
                         'runs': s['runs']} for i, s in enumerate(sessions)]}
    json.dump(out, open(a.out, 'w'), indent=1)
    tot = sum(r['est_hours'] for r in runs)
    print(f'{len(runs)} runs, {tot:.0f} run-hours (with margin {a.margin}) -> {len(sessions)} sessions of {a.workers} workers')
    for s in out['sessions']:
        print(f"  session {s['session']:2d}: {len(s['runs']):3d} runs, about {s['est_hours']:.1f} h")
    print(f'with 2 notebooks at a time: about {sum(s["est_hours"] for s in out["sessions"]) / 2 / 24:.1f} days')
