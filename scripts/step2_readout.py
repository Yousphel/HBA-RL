"""
step2_readout.py - the pre-committed reading of the Step 2 runs (config/step2_frozen.json, reading_rules;
Step 1 Close-out and Step 2 Guide, sections 1 (D1, D8), 5.2 and 6).

Written and committed BEFORE any Step 2 result is read. It only reads
  results/logs_s2/eval_N{N}_L{load}_{value}_{agent}_seed{seed}.csv   (one row per test window)
  results/runs_s2/{cell}/{agent}/seed{seed}/eval_summary.json         (decision times)
  results/runs_s2/{cell}/{agent}/seed{seed}/run_config.json           (parameter counts, D)

Unit of analysis: the seed mean of profit over the 100 test windows (10 seeds per learned arm).

  Control per cell (D8)  random routing below BOTH HBA-RL and matched Flat PPO, Welch on seed means,
                         Holm over these two, p < 0.05. A cell where it fails is descriptive only and leaves
                         every family. The study does not stop.
  Primary family         HBA-RL vs matched Flat PPO at 5, 20 and 50 nodes, load 0.7, V1. Welch on seed
                         means, Holm over the sizes that pass the control, TOST at +/-2% (D1):
                         diff% = (mean HBA-RL - mean matched) / mean matched x 100; equivalent if the 90% CI
                         of diff% lies inside -2 .. +2.
  Class per size         checked in order: helps (HBA-RL above, Holm p < 0.05, 95% CI above 0); worse
                         (matched above, Holm p < 0.05); equivalent (TOST); inconclusive. A significant
                         difference inside +/-2% is flagged, not reclassified.
  Overall class (5.2)    helps: at least one size helps and none worse; worse: at least one worse and none
                         helps; equivalent: every size equivalent; mixed: anything else.
  Secondary families     load (20 nodes, 0.5 and 0.9), value (20 nodes, V2 and V3), ABL-3 (5/20/50), unmatched Flat
                         PPO (5, one test), heuristics (per cell and learned agent): Holm within each
                         family. No claim rests on a secondary result alone.
  Overhead               decision time per ROUTE and PICK decision: median over seeds of the per-run
                         median and 95th percentile (ms); parameters from run_config.json.

The read-out refuses to run while any run of the frozen matrix is missing (use --allow-incomplete only to
test the script). Three points the frozen text leaves open were decided before any result was read (DECISION 1-3 below).

    python scripts/step2_readout.py [--results results] [--out results/tables_s2]
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from equivalence import holm, tost          # noqa: E402
from stats import welch                     # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHA = 0.05
HBA, MATCHED, UNMATCHED, ABL3, CONTROL = 'hba_rl', 'flat_matched', 'flat_unmatched', 'abl3', 'random_routing'
LABEL = {HBA: 'HBA-RL', MATCHED: 'Flat PPO (matched)', UNMATCHED: 'Flat PPO', ABL3: 'ABL-3 (zero subgoal)',
         CONTROL: 'Random routing'}
HEURISTICS = ['First-Fit', 'Best-Fit', 'Priority-Based', 'Cost-Aware', 'SJF', 'Round-Robin', 'EDF',
              'Value-Density']
N_WINDOWS = 100

# Three points the frozen text leaves open, decided on 19 Dec 2026 BEFORE any Step 2 result was read
# (to be reported to the supervisor with the read-out):
# DECISION 1: the V2 and V3 cells have no random-routing arm (run matrix, guide 5.1), and D8 needs the
#   control in a cell before it enters a family. They stay descriptive (no class); the frozen tag forbids
#   adding arms. ('borrow_v1' would use the 20-node, load 0.7, V1 control; not used.)
VALUE_CELLS_CONTROL = 'descriptive'
# DECISION 2: heuristics are deterministic (one evaluation, seed 0). A learned agent is compared with a
#   heuristic by a one-sample t-test of its 10 seed means against the heuristic's mean profit over the same
#   100 windows (same unit of analysis as the primary test). Holm within each cell and learned agent.
# DECISION 3: families as listed in the frozen reading_rules: load = 0.5 and 0.9 at 20 nodes (0.7 is in the
#   primary family); ABL-3 = 5, 20 and 50 nodes (three tests); unmatched Flat PPO at 5 nodes = one test.
DECISIONS = [
    "DECISION 1 (19 Dec): V2/V3 cells have no random-routing arm -> " + VALUE_CELLS_CONTROL,
    "DECISION 2 (19 Dec): learned agent vs heuristic = one-sample t-test of 10 seed means vs the heuristic's mean",
    "DECISION 3 (19 Dec): load family = 0.5, 0.9 at 20 nodes; ABL-3 family = 5/20/50 nodes; unmatched = one test",
]


def cell_name(n, load, value):
    return f'N{n}_L{load}_{value}'


def load_logs(results):
    """Seed-mean profit per (cell, agent, seed) from the per-window evaluation logs."""
    pat = re.compile(r'eval_(N\d+_L[\d.]+_v\d)_(.+)_seed(\d+)\.csv$')
    rows = []
    for f in sorted(glob.glob(os.path.join(results, 'logs_s2', 'eval_*.csv'))):
        m = pat.search(os.path.basename(f))
        if not m:
            continue
        d = pd.read_csv(f)
        rows.append(dict(cell=m[1], agent=m[2], seed=int(m[3]), windows=len(d), profit=d.profit.mean(),
                         sla_pct=d.sla_pct.mean(), revenue=d.revenue.mean(), cost=d.cost.mean(),
                         penalties=d.penalties.mean()))
    return pd.DataFrame(rows, columns=['cell', 'agent', 'seed', 'windows', 'profit', 'sla_pct', 'revenue',
                                       'cost', 'penalties'])


def completeness(st, matrix, seeds):
    """Missing runs and runs with the wrong number of test windows."""
    missing, short = [], []
    have = {(r.cell, r.agent, r.seed): r.windows for r in st.itertuples()}
    for c in matrix['cells']:
        cell = cell_name(c['nodes'], c['load'], c['value'])
        need = [(a, s) for a in c['agents'] for s in seeds] + [(h, 0) for h in HEURISTICS]
        for a, s in need:
            w = have.get((cell, a, s))
            if w is None:
                missing.append(f'{cell} {a} seed {s}')
            elif w != N_WINDOWS:
                short.append(f'{cell} {a} seed {s}: {w} windows')
    return missing, short


def seed_means(st, cell, agent):
    return st[(st.cell == cell) & (st.agent == agent)].sort_values('seed')['profit'].to_numpy()


def compare(a, b):
    """Agent a vs agent b on seed means: Welch (95% CI) and TOST at +/-2% of b's mean (D1)."""
    w = welch(a, b)
    t = tost(a, b)                          # a minus b; margin = 2% of b's mean
    ref = abs(b.mean())
    return dict(n_a=len(a), n_b=len(b), mean_a=a.mean(), mean_b=b.mean(), diff=w['diff'],
                diff_pct=100 * w['diff'] / ref, p=w['p'], ci95_low=w['ci_low'], ci95_high=w['ci_high'],
                ci95_pct_low=100 * w['ci_low'] / ref, ci95_pct_high=100 * w['ci_high'] / ref,
                tost_ci90_pct_low=100 * t['ci90_low'] / ref, tost_ci90_pct_high=100 * t['ci90_high'] / ref,
                margin=t['margin'], tost_equivalent=t['equivalent'])


def compare_fixed(a, value):
    """Learned agent (seed means) vs a deterministic heuristic (one mean): one-sample t-test (DECISION 2)."""
    a = np.asarray(a, float)
    n = len(a)
    se = a.std(ddof=1) / np.sqrt(n)
    diff = a.mean() - value
    tval = diff / se if se > 0 else np.nan
    p = 2 * sps.t.sf(abs(tval), n - 1) if se > 0 else np.nan
    half = sps.t.ppf(0.975, n - 1) * se
    ref = abs(value)
    return dict(n_a=n, n_b=1, mean_a=a.mean(), mean_b=value, diff=diff, diff_pct=100 * diff / ref, p=p,
                ci95_low=diff - half, ci95_high=diff + half, ci95_pct_low=100 * (diff - half) / ref,
                ci95_pct_high=100 * (diff + half) / ref)


def classify(r):
    """Class of one HBA-RL vs matched comparison (frozen reading_rules, outcome_classes)."""
    sig = r['p_holm'] < ALPHA
    if sig and r['diff'] > 0 and r['ci95_low'] > 0:
        c = 'helps'
    elif sig and r['diff'] < 0:
        c = 'worse'
    elif r['tost_equivalent']:
        return 'equivalent'
    else:
        return 'inconclusive'
    return c + (' (also inside +/-2%)' if r['tost_equivalent'] else '')


def overall(classes):
    """Overall class over the sizes in the primary family (guide 5.2)."""
    if not classes:
        return 'no inference (no size passed the control)'
    base = [c.split(' (')[0] for c in classes]
    if 'helps' in base and 'worse' not in base:
        return 'helps'
    if 'worse' in base and 'helps' not in base:
        return 'worse'
    if all(c == 'equivalent' for c in base):
        return 'equivalent'
    return 'mixed'


def family(rows):
    for r, p in zip(rows, holm([r['p'] for r in rows])):
        r['p_holm'] = p
    return rows


def overhead(results, matrix, seeds):
    rows = []
    for c in matrix['cells']:
        if not (c['load'] == 0.7 and c['value'] == 'v1'):
            continue
        cell = cell_name(c['nodes'], c['load'], c['value'])
        for a in c['agents']:
            rec = []
            for s in seeds:
                d = os.path.join(results, 'runs_s2', cell, a, f'seed{s}')
                try:
                    es = json.load(open(os.path.join(d, 'eval_summary.json')))
                    rc = json.load(open(os.path.join(d, 'run_config.json')))
                except FileNotFoundError:
                    continue
                rec.append(dict(route_med=es['decision_time_route']['median_ms'],
                                route_p95=es['decision_time_route']['p95_ms'],
                                pick_med=es['decision_time_pick']['median_ms'],
                                pick_p95=es['decision_time_pick']['p95_ms'],
                                train_min=es['training_minutes'], decisions=es['training_decisions'],
                                params=rc['parameters']))
            if not rec:
                continue
            d = pd.DataFrame(rec)
            rows.append(dict(nodes=c['nodes'], agent=LABEL[a], runs=len(d), parameters=int(d.params.iloc[0]),
                             route_median_ms=d.route_med.median(), route_p95_ms=d.route_p95.median(),
                             pick_median_ms=d.pick_med.median(), pick_p95_ms=d.pick_p95.median(),
                             training_hours_median=d.train_min.median() / 60,
                             training_decisions_min=int(d.decisions.min())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--matrix', default=os.path.join(ROOT, 'config', 'step2_run_matrix.json'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'tables_s2'))
    ap.add_argument('--allow-incomplete', action='store_true', help='testing only')
    a = ap.parse_args()
    matrix = json.load(open(a.matrix))
    seeds = matrix['seeds']
    st = load_logs(a.results)
    pd.set_option('display.width', 250)

    missing, short = completeness(st, matrix, seeds)
    print(f'Runs found: {len(st)}. Missing: {len(missing)}. Wrong window count: {len(short)}.')
    for m in missing[:20] + short[:20]:
        print('  ', m)
    if (missing or short) and not a.allow_incomplete:
        sys.exit('Read-out stopped: the frozen matrix is not complete. Rerun the missing runs first.')

    cells = {cell_name(c['nodes'], c['load'], c['value']): c for c in matrix['cells']}

    # 1. control per cell (D8)
    ctl_rows, passed = [], {}
    for cell, c in cells.items():
        if CONTROL not in c['agents']:
            continue
        ctl = seed_means(st, cell, CONTROL)
        fam = []
        for ref in (HBA, MATCHED):
            r = dict(table='control', cell=cell, comparison=f'{LABEL[CONTROL]} vs {LABEL[ref]}')
            r.update(compare(ctl, seed_means(st, cell, ref)))
            fam.append(r)
        family(fam)
        for r in fam:
            r['outcome'] = 'control detected' if (r['diff'] < 0 and r['p_holm'] < ALPHA) else 'NOT detected'
        passed[cell] = all(r['outcome'] == 'control detected' for r in fam)
        ctl_rows += fam
    for cell, c in cells.items():
        if cell not in passed:
            passed[cell] = (passed.get(cell_name(20, 0.7, 'v1'), False)
                            if VALUE_CELLS_CONTROL == 'borrow_v1' else False)

    def hba_vs_matched(cell_list, table):
        rows = []
        for cell in cell_list:
            r = dict(table=table, cell=cell, comparison=f'{LABEL[HBA]} vs {LABEL[MATCHED]}')
            r.update(compare(seed_means(st, cell, HBA), seed_means(st, cell, MATCHED)))
            r['in_family'] = passed[cell]
            rows.append(r)
        family([r for r in rows if r['in_family']])
        for r in rows:
            r['outcome'] = classify(r) if r['in_family'] else 'descriptive (control not passed)'
        return rows

    # 2. primary family, 3. load family, 4. value family
    prim = hba_vs_matched([cell_name(n, 0.7, 'v1') for n in (5, 20, 50)], 'primary')
    load_f = hba_vs_matched([cell_name(20, l, 'v1') for l in (0.5, 0.9)], 'load')
    value_f = hba_vs_matched([cell_name(20, 0.7, v) for v in ('v2', 'v3')], 'value')
    ovr = overall([r['outcome'] for r in prim if r['in_family']])

    # 5. ABL-3 (one family of three sizes) and unmatched Flat PPO (one test), DECISION 3
    abl = []
    for pairs in ([(cell_name(n, 0.7, 'v1'), ABL3) for n in (5, 20, 50)], [(cell_name(5, 0.7, 'v1'), UNMATCHED)]):
        fam = []
        for cell, other in pairs:
            r = dict(table='ablation', cell=cell, comparison=f'{LABEL[HBA]} vs {LABEL[other]}')
            r.update(compare(seed_means(st, cell, HBA), seed_means(st, cell, other)))
            r['in_family'] = passed[cell]
            fam.append(r)
        family([r for r in fam if r['in_family']])
        abl += fam
    for r in abl:
        if not r['in_family']:
            r['outcome'] = 'descriptive (control not passed)'
        elif r['p_holm'] < ALPHA:
            r['outcome'] = 'HBA-RL higher' if r['diff'] > 0 else 'HBA-RL lower'
        else:
            r['outcome'] = 'equivalent' if r['tost_equivalent'] else 'no significant difference'

    # 6. heuristics: one family per cell and learned agent
    heur = []
    for cell, c in cells.items():
        for ag in (HBA, MATCHED):
            fam = []
            for h in HEURISTICS:
                hv = st[(st.cell == cell) & (st.agent == h)]['profit']
                if hv.empty:
                    continue
                r = dict(table='heuristics', cell=cell, comparison=f'{LABEL[ag]} vs {h}')
                r.update(compare_fixed(seed_means(st, cell, ag), float(hv.iloc[0])))
                r['in_family'] = passed[cell]
                fam.append(r)
            if passed[cell]:
                family(fam)
            for r in fam:
                if not r['in_family']:
                    r['outcome'] = 'descriptive (control not passed)'
                elif r['p_holm'] < ALPHA:
                    r['outcome'] = 'learned higher' if r['diff'] > 0 else 'heuristic higher'
                else:
                    r['outcome'] = 'no significant difference'
            heur += fam

    out = pd.DataFrame(ctl_rows + prim + load_f + value_f + abl + heur)
    ovh = overhead(a.results, matrix, seeds)
    means = (st.groupby(['cell', 'agent'])[['profit', 'sla_pct', 'revenue', 'cost', 'penalties']]
               .agg(['mean', 'std', 'count']).round(4))
    os.makedirs(a.out, exist_ok=True)
    out.to_csv(os.path.join(a.out, 'step2_readout.csv'), index=False)
    ovh.to_csv(os.path.join(a.out, 'step2_overhead.csv'), index=False)
    means.to_csv(os.path.join(a.out, 'step2_means.csv'))

    cols = ['table', 'cell', 'comparison', 'n_a', 'n_b', 'mean_a', 'mean_b', 'diff_pct', 'p', 'p_holm',
            'ci95_pct_low', 'ci95_pct_high', 'tost_ci90_pct_low', 'tost_ci90_pct_high', 'outcome']
    for t in ('control', 'primary', 'load', 'value', 'ablation', 'heuristics'):
        part = out[out.table == t]
        if not part.empty:
            print(f'\n== {t} ==')
            print(part[[c for c in cols if c in part.columns]].round(4).to_string(index=False))
    if not ovh.empty:
        print('\n== overhead (load 0.7, V1) ==')
        print(ovh.round(4).to_string(index=False))
    print('\nCells that passed the control:', sorted(k for k, v in passed.items() if v))
    print('Cells that did NOT pass (descriptive only):', sorted(k for k, v in passed.items() if not v))
    print('\nPRIMARY, per size:', {r['cell']: r['outcome'] for r in prim})
    print('PRIMARY, overall class (guide 5.2):', ovr)
    print('\n' + '\n'.join(DECISIONS))
    print(f'\nWritten to {a.out}')


if __name__ == '__main__':
    main()
