"""
Build trace-driven workloads from Alibaba cluster-trace-gpu-v2020 (CC BY 4.0).
Cite: Weng et al., MLaaS in the Wild, NSDI 2022.

Inputs (CSV, no header rows, from the trace download):
  pai_job_table.csv    job_name,inst_id,user,status,start_time,end_time
  pai_task_table.csv   job_name,task_name,inst_num,status,start_time,end_time,plan_cpu,plan_mem,plan_gpu,gpu_type
  pai_machine_spec.csv machine,gpu_type,cap_cpu,cap_mem,cap_gpu
Units (trace README): times in seconds, job start_time = submission,
plan_cpu and plan_gpu in percent (600 = 6 cores, 50 = half a GPU), plan_mem in GB,
cap_cpu in cores, cap_gpu in GPUs, cap_mem in GB.

Outputs in --out:
  jobs_N{N}.csv          one row per job that fits at least one drawn node
  workload_config.json   nodes, compression factors, windows, seeds, SHA-256 of every output
Run once, BEFORE any training. Commit the config. Never edit it after results exist.

Example:
  python data/make_alibaba_workload.py --trace-dir ~/traces/v2020 --out data/alibaba \
     --v1-quantiles data/v1_value_quantiles.csv --slack-low 1.5 --slack-high 4.0
"""
import argparse, hashlib, json, os
import numpy as np
import pandas as pd

JOB_COLS = ['job_name', 'inst_id', 'user', 'status', 'start_time', 'end_time']
TASK_COLS = ['job_name', 'task_name', 'inst_num', 'status', 'start_time', 'end_time',
             'plan_cpu', 'plan_mem', 'plan_gpu', 'gpu_type']
SPEC_COLS = ['machine', 'gpu_type', 'cap_cpu', 'cap_mem', 'cap_gpu']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_jobs(d, a_empty_gpu_is_zero=True):
    jobs = pd.read_csv(os.path.join(d, 'pai_job_table.csv'), header=None, names=JOB_COLS)
    tasks = pd.read_csv(os.path.join(d, 'pai_task_table.csv'), header=None, names=TASK_COLS)
    n0 = jobs.job_name.nunique()
    jobs = jobs[jobs.status == 'Terminated'][['job_name', 'start_time']].drop_duplicates('job_name')
    bad = tasks.loc[tasks.status != 'Terminated', 'job_name'].unique()
    tasks = tasks[~tasks.job_name.isin(bad) & tasks.job_name.isin(jobs.job_name)]
    # An empty plan_gpu is a CPU-only task (the trace README's parameter-server example has plan_gpu = 0;
    # in the CSV that cell is empty), so it counts as 0 GPUs. A job with any task that has no CPU or memory
    # request, or no start/end time, is dropped whole, so every kept job carries its complete request.
    if a_empty_gpu_is_zero:
        tasks = tasks.assign(plan_gpu=tasks.plan_gpu.fillna(0.0))
    else:                                               # the pack's original rule
        tasks = tasks.dropna(subset=['plan_gpu'])
    bad = tasks.loc[tasks[['plan_cpu', 'plan_mem', 'start_time', 'end_time', 'inst_num']].isna().any(axis=1),
                    'job_name'].unique()
    tasks = tasks[~tasks.job_name.isin(bad)]
    tasks = tasks.assign(cpu=tasks.plan_cpu / 100 * tasks.inst_num,
                         gpu=tasks.plan_gpu / 100 * tasks.inst_num,
                         mem=tasks.plan_mem * tasks.inst_num)
    agg = tasks.groupby('job_name').agg(cpu=('cpu', 'sum'), gpu=('gpu', 'sum'), mem=('mem', 'sum'),
                                        t_start=('start_time', 'min'), t_end=('end_time', 'max'))
    df = jobs.merge(agg, left_on='job_name', right_index=True)
    df = df.rename(columns={'start_time': 'arrival'})
    df['duration'] = df.t_end - df.t_start
    df = df[(df.duration > 0) & (df.cpu > 0) & (df.mem > 0)]
    df = df.sort_values('arrival').reset_index(drop=True)
    return df[['job_name', 'arrival', 'duration', 'cpu', 'gpu', 'mem']], n0


def draw_nodes(spec, N, rng):
    """Stratified draw of GPU machines: type shares follow the trace (largest remainder)."""
    g = spec[spec.cap_gpu > 0]
    share = g.gpu_type.value_counts(normalize=True).sort_index()
    raw = share * N
    k = np.floor(raw).astype(int)
    for t in (raw - k).sort_values(ascending=False).index[: N - k.sum()]:
        k[t] += 1
    rows = []
    for t, c in k.items():
        if c > 0:
            rows.append(g[g.gpu_type == t].sample(n=c, random_state=int(rng.integers(1 << 31))))
    return pd.concat(rows)[['machine', 'gpu_type', 'cap_cpu', 'cap_gpu', 'cap_mem']].reset_index(drop=True)


def fits_any(df, nodes):
    ok = np.zeros(len(df), dtype=bool)
    for _, n in nodes.iterrows():
        ok |= (df.cpu <= n.cap_cpu) & (df.gpu <= n.cap_gpu) & (df.mem <= n.cap_mem)
    return ok


def gpu_load(df, nodes, t_a, t_b):
    s = df[(df.arrival >= t_a) & (df.arrival < t_b)]
    return float((s.gpu * s.duration).sum() / (nodes.cap_gpu.sum() * (t_b - t_a)))


def cpu_load(df, nodes, t_a, t_b):
    s = df[(df.arrival >= t_a) & (df.arrival < t_b)]
    return float((s.cpu * s.duration).sum() / (nodes.cap_cpu.sum() * (t_b - t_a)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--nodes', type=int, nargs='+', default=[5, 20, 50])
    ap.add_argument('--loads', type=float, nargs='+', default=[0.5, 0.7, 0.9])
    ap.add_argument('--train-frac', type=float, default=0.8)
    ap.add_argument('--jobs-per-node', type=int, default=20)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--v1-quantiles', required=True, help='CSV, one column "value", 101 quantiles of the Criteo-derived value distribution')
    ap.add_argument('--slack-low', type=float, required=True, help='copy from the current environment')
    ap.add_argument('--slack-high', type=float, required=True, help='copy from the current environment')
    ap.add_argument('--v3-sigma', type=float, default=1.0)
    ap.add_argument('--settings', default='config/step2_settings.json')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    s2 = json.load(open(a.settings))
    df, n_all = load_jobs(a.trace_dir, s2['empty_gpu_request_is_zero']['value'])
    spec = pd.read_csv(os.path.join(a.trace_dir, 'pai_machine_spec.csv'), header=None, names=SPEC_COLS)
    t_min, t_max = df.arrival.min(), df.arrival.max()
    t_split = t_min + a.train_frac * (t_max - t_min)

    # job attributes fixed once, shared by every cluster size
    q = pd.read_csv(a.v1_quantiles)['value'].to_numpy()
    u = rng.uniform(0, 1, len(df))
    df['v1'] = np.interp(u, np.linspace(0, 1, len(q)), q)              # inverse CDF from quantiles
    ref = spec[spec.cap_gpu > 0][['cap_cpu', 'cap_gpu', 'cap_mem']].median()
    dom = np.maximum.reduce([df.gpu / ref.cap_gpu, df.cpu / ref.cap_cpu, df.mem / ref.cap_mem])
    v2 = dom * df.duration / 3600.0                                    # dominant-share hours
    df['v2'] = v2 * df.v1.mean() / v2.mean()
    v3 = rng.lognormal(0.0, a.v3_sigma, len(df))
    df['v3'] = v3 * df.v1.mean() / v3.mean()
    df['slack'] = rng.uniform(a.slack_low, a.slack_high, len(df))

    cfg = {'trace': 'alibaba cluster-trace-gpu-v2020', 'licence': 'CC BY 4.0', 'seed': a.seed,
           'empty_gpu_request_is_zero': s2['empty_gpu_request_is_zero']['value'], 'jobs_in_trace': int(n_all), 'jobs_after_filters': int(len(df)),
           'train_period': [float(t_min), float(t_split)], 'test_period': [float(t_split), float(t_max)],
           'value_v2': 'dominant-share hours scaled to V1 mean', 'value_v3': f'lognormal sigma={a.v3_sigma} scaled to V1 mean',
           'clusters': {}}
    for N in a.nodes:
        nodes = draw_nodes(spec, N, rng)
        ok = fits_any(df, nodes)
        d = df[ok].reset_index(drop=True)
        nat = gpu_load(d, nodes, t_min, t_split)                       # TRAINING period only
        nat_cpu = cpu_load(d, nodes, t_min, t_split)
        W = a.jobs_per_node * N
        tr_idx = np.flatnonzero(d.arrival < t_split)
        te_idx = np.flatnonzero(d.arrival >= t_split)
        train_w = [int(i) for i in tr_idx[: len(tr_idx) - W + 1: W]]
        test_w = [int(i) for i in te_idx[: len(te_idx) - W + 1: W]]
        path = os.path.join(a.out, f'jobs_N{N}.csv')
        d.to_csv(path, index=False)
        cfg['clusters'][str(N)] = {
            'nodes': nodes.to_dict(orient='records'),
            'jobs_dropped_no_fit': int((~ok).sum()),
            'natural_gpu_load_train': nat, 'natural_cpu_load_train': nat_cpu,
            'compression': {str(L): L / nat for L in a.loads},
            'cpu_load_after_compression': {str(L): nat_cpu * L / nat for L in a.loads},
            'window_size': W, 'train_windows': train_w, 'test_windows': test_w,
            'jobs_csv': os.path.basename(path), 'sha256': sha256(path)}
        print(f'N={N}: {len(d)} jobs, dropped {int((~ok).sum())}, natural GPU load {nat:.4f}, '
              f'{len(train_w)} train / {len(test_w)} test windows')
    with open(os.path.join(a.out, 'workload_config.json'), 'w') as f:
        json.dump(cfg, f, indent=1)
    print('config written. Commit it now, before any training.')


def episode_jobs(csv_path, cfg_cluster, start, load, value_col='v1'):
    """Build one episode (list of env Job) from a window start index."""
    from env.event_scheduler import Job
    d = pd.read_csv(csv_path)
    W = cfg_cluster['window_size']
    w = d.iloc[start: start + W]
    c = cfg_cluster['compression'][str(load)]
    t0 = w.arrival.iloc[0]
    out = []
    for i, r in enumerate(w.itertuples()):
        arr = (r.arrival - t0) / c                                      # compress inter-arrival gaps
        out.append(Job(i, arr, r.duration, r.cpu, r.gpu, r.mem, getattr(r, value_col),
                       arr + r.duration * r.slack))
    return out


if __name__ == '__main__':
    main()
