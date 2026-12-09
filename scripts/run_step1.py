"""
run_step1.py - parallel training runner for the repair step 1 rerun (5 nodes). Training only; evaluation is
scripts/eval_all.py, then scripts/step1_readout.py.

Arms per (dataset, seed), primary arms first so that they finish first:
  HBA-RL, Flat PPO (matched), random-routing control, Flat PPO (original), ABL-2, ABL-3,
  ABL-4 at p = 0.6 and 0.9 for HBA-RL, Flat PPO (original) and Flat PPO (matched).

    SEEDS="7 42 123 456 11" DATASETS="synth" EPISODES=2000 python scripts/run_step1.py

Finished runs are skipped (the training scripts skip a run whose training_summary.json exists), so a session
that stops can be restarted with the same settings.
"""
import concurrent.futures as cf
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "7 42 123 456 11 22 33 44 55 66").split()]
DATASETS = os.environ.get("DATASETS", "synth").split()
EPS = int(os.environ.get("EPISODES", "2000"))
WORKERS = int(os.environ.get("WORKERS", os.cpu_count() or 1))
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def chain(ds, s):
    c = ["criteo"] if ds == "criteo" else []
    hrl = ["python", "scripts/train_hrl_scheduler.py"] + c
    flat = ["python", "scripts/train_flat_ppo.py"] + c
    base = ["--seed", str(s), "--episodes", str(EPS)]
    runs = [("hba-rl", hrl + base),
            ("ABL-1 matched", flat + base + ["--matched"]),
            ("control random routing", hrl + base + ["--random-routing", "--tag", "random_routing"]),
            ("flat original", flat + base),
            ("ABL-2", hrl + base + ["--no-shaping", "--tag", "abl2_noshaping"]),
            ("ABL-3", hrl + base + ["--zero-subgoal", "--tag", "abl3_zerosubgoal"])]
    for p in ("0.6", "0.9"):
        tag = ["--arrival-prob", p, "--tag", f"abl4_p{p}"]
        runs += [(f"ABL-4 hba p={p}", hrl + base + tag),
                 (f"ABL-4 flat p={p}", flat + base + tag),
                 (f"ABL-4 matched p={p}", flat + base + ["--matched"] + tag)]
    return runs


def job(ds, s, k, name, cmd):
    t0 = time.time()
    with open(os.path.join(ROOT, "results", "logs", "jobs", f"{ds}_seed{s}_{k:02d}.txt"), "a") as log:
        rc = subprocess.run(cmd, cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT).returncode
    return f"[{int(time.time() - t0)} s] {name} {ds} seed {s}" + ("" if rc == 0 else f"  FAILED rc={rc}"), rc


def main():
    os.makedirs(os.path.join(ROOT, "results", "logs", "jobs"), exist_ok=True)
    # one queue ordered by arm, so every seed's primary arms run before any secondary arm
    queue = [(k, ds, s, name, cmd) for ds in DATASETS for s in SEEDS for k, (name, cmd) in enumerate(chain(ds, s))]
    queue.sort(key=lambda q: q[0])
    print(f"{len(queue)} runs, {WORKERS} workers, datasets {DATASETS}, seeds {SEEDS}, {EPS} episodes", flush=True)
    t0, failed = time.time(), []
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(job, ds, s, k, name, cmd) for k, ds, s, name, cmd in queue]
        for i, f in enumerate(cf.as_completed(futs), 1):
            msg, rc = f.result()
            print(f"{i}/{len(queue)} {msg}  (elapsed {int((time.time() - t0) / 60)} min)", flush=True)
            if rc:
                failed.append(msg)
    print("FAILED:\n  " + "\n  ".join(failed) if failed else "All runs finished.")


if __name__ == "__main__":
    main()
