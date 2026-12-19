"""
make_figures_s2.py - the two Step 2 figures (Step 1 Close-out and Step 2 Guide, section 6), rebuilt from
the output files only:

  Fig1.pdf  Profit by cluster size (5, 20, 50 nodes; load 0.7; V1). One panel per size; each arm keeps the same
            position in every panel. For each arm the
            mean of the 10 seed means with its 95% confidence interval (t, 9 df); small dots are the seed
            means. Each panel has its own profit scale, since profit grows with the number of nodes.
  Fig2.pdf  Decision time by cluster size (load 0.7; V1). Left panel ROUTE decisions, right panel PICK
            decisions. Marker = median over seeds of the per-run median time per decision; the bar runs
            up to the median over seeds of the per-run 95th percentile. Log scale.

Vector PDF, no in-plot titles, sentence-case axis labels with units, one fixed colour and marker per arm.
    python scripts/make_figures_s2.py [--results results] [--out results/figures_s2]
"""
import argparse
import glob
import json
import os
import re

import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt       # noqa: E402
import numpy as np                    # noqa: E402
import pandas as pd                   # noqa: E402
from scipy import stats as sps        # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ['hba_rl', 'flat_matched', 'abl3', 'flat_unmatched', 'random_routing']
LABEL = {'hba_rl': 'HBA-RL', 'flat_matched': 'Flat PPO (matched)', 'abl3': 'ABL-3 (zero subgoal)',
         'flat_unmatched': 'Flat PPO (unmatched)', 'random_routing': 'Random routing'}
COLOR = {'hba_rl': '#257de0', 'flat_matched': '#f47230', 'abl3': '#00b894', 'flat_unmatched': '#f2a600',
         'random_routing': '#ee7fac'}
MARKER = {'hba_rl': 'o', 'flat_matched': 's', 'abl3': '^', 'flat_unmatched': 'D', 'random_routing': 'v'}
SIZES = (5, 20, 50)
TEXT, GRID = '#333333', '#e6e6e6'

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': '#999999',
                     'axes.labelcolor': TEXT, 'xtick.color': TEXT, 'ytick.color': TEXT,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})


def seed_means(results):
    pat = re.compile(r'eval_(N(\d+)_L0\.7_v1)_(.+)_seed(\d+)\.csv$')
    rows = []
    for f in glob.glob(os.path.join(results, 'logs_s2', 'eval_N*_L0.7_v1_*_seed*.csv')):
        m = pat.search(os.path.basename(f))
        if m and m[3] in ARMS:
            rows.append(dict(nodes=int(m[2]), agent=m[3], seed=int(m[4]), profit=pd.read_csv(f).profit.mean()))
    return pd.DataFrame(rows)


def times(results):
    rows = []
    for f in glob.glob(os.path.join(results, 'runs_s2', 'N*_L0.7_v1', '*', 'seed*', 'eval_summary.json')):
        parts = f.split(os.sep)
        agent, nodes = parts[-3], int(re.match(r'N(\d+)_', parts[-4])[1])
        if agent not in ARMS:
            continue
        es = json.load(open(f))
        rows.append(dict(nodes=nodes, agent=agent, route_med=es['decision_time_route']['median_ms'],
                         route_p95=es['decision_time_route']['p95_ms'], pick_med=es['decision_time_pick']['median_ms'],
                         pick_p95=es['decision_time_pick']['p95_ms']))
    return pd.DataFrame(rows)


def legend(fig, arms):
    handles = [plt.Line2D([], [], color=COLOR[a], marker=MARKER[a], linestyle='', markersize=7) for a in arms]
    fig.legend(handles, [LABEL[a] for a in arms], loc='upper center', ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.5, fontsize=8.5)


def fig1(sm, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    shown = []
    for ax, n in zip(axes, SIZES):
        arms = [a for a in ARMS if not sm[(sm.nodes == n) & (sm.agent == a)].empty]
        for a in arms:
            i = ARMS.index(a)
            v = sm[(sm.nodes == n) & (sm.agent == a)].profit.to_numpy()
            mean = v.mean()
            half = sps.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0
            jitter = np.linspace(-0.16, 0.16, len(v))
            ax.scatter(i + jitter, v, s=9, color=COLOR[a], alpha=0.35, linewidths=0, zorder=2)
            ax.errorbar(i, mean, yerr=half, color=COLOR[a], marker=MARKER[a], markersize=7, capsize=3,
                        elinewidth=1.5, markeredgecolor='white', markeredgewidth=1, zorder=3)
            if a not in shown:
                shown.append(a)
        ax.set_xticks(range(len(ARMS)))
        ax.set_xticklabels([])
        ax.set_xlim(-0.6, len(ARMS) - 0.4)
        ax.set_xlabel(f'{n} nodes')
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis='x', length=0)
    axes[0].set_ylabel('Mean profit per test window ($)')
    legend(fig, [a for a in ARMS if a in shown])
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(os.path.join(out, 'Fig1.pdf'))
    fig.savefig(os.path.join(out, 'Fig1.png'), dpi=200)
    plt.close(fig)


def fig2(tm, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    g = tm.groupby(['agent', 'nodes']).median().reset_index()
    arms = [a for a in ARMS if a in set(g.agent)]
    offs = {a: (i - (len(arms) - 1) / 2) * 0.12 for i, a in enumerate(arms)}
    for ax, kind, name in ((axes[0], 'route', 'ROUTE decisions'), (axes[1], 'pick', 'PICK decisions')):
        for a in arms:
            d = g[g.agent == a].sort_values('nodes')
            x = np.array([SIZES.index(n) for n in d.nodes]) + offs[a]
            med, p95 = d[f'{kind}_med'].to_numpy(), d[f'{kind}_p95'].to_numpy()
            ax.vlines(x, med, p95, color=COLOR[a], linewidth=1.5, zorder=2)
            ax.plot(x, med, color=COLOR[a], marker=MARKER[a], markersize=7, linewidth=1 if len(x) > 1 else 0,
                    markeredgecolor='white', markeredgewidth=1, zorder=3)
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks(range(len(SIZES)))
        ax.set_xticklabels([str(n) for n in SIZES])
        ax.set_xlim(-0.5, len(SIZES) - 0.5)
        ax.set_xlabel(f'Cluster size (nodes), {name}')
        ax.grid(axis='y', color=GRID, linewidth=0.8, which='major')
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Time per decision (ms)')
    legend(fig, arms)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(os.path.join(out, 'Fig2.pdf'))
    fig.savefig(os.path.join(out, 'Fig2.png'), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'figures_s2'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sm, tm = seed_means(a.results), times(a.results)
    if sm.empty or tm.empty:
        raise SystemExit('No Step 2 output files found under ' + a.results)
    fig1(sm, a.out)
    fig2(tm, a.out)
    print('Runs used:', len(sm), 'profit,', len(tm), 'timing. Written: Fig1.pdf, Fig2.pdf (+ PNG previews) in', a.out)


if __name__ == '__main__':
    main()
