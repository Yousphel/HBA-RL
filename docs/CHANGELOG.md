# Change log (tied to supervisor issue IDs)

| ID | Change |
|---|---|
| A1 | One `evaluation.evaluate()` for all methods; same split, seeds 42+e, deterministic actions |
| A2 | Penalties separated from cost; profit = revenue - penalties - cost; `penalties` column |
| A3 | Single SLA formula |
| A4 | Both SD columns in R1 |
| A12 | Reward components logged per episode (`r_*`) |
| A13 | Routing share counted on evaluation only (deterministic) |
| A15 | State observes all 5 nodes (`--legacy-observation` for the old 3-node state) |
| A16 | Offered load per resource in `workload_stats.py` |
| ABL-1..4 | `--matched`, `--no-shaping`, `--zero-subgoal`, `--arrival-prob` (with `--tag`) |
| Bugs found | Criteo episodes replayed ~30 identical rows; learned agents and heuristics saw different seeds/shuffles; shaping applied to non-admitted routes; penalties folded into cost; stochastic evaluation; training/eval seed collisions. **All earlier numbers are void; re-run everything.** |
| D3 | M1 now has HBA-RL macro / micro / Flat / Flat matched columns; unmatched rows flagged |
| D7 | Flat PPO patience (300, checked each episode) documented; `--matched` uses the 50-episode grid |
| D17 | R6 ablation table (variant vs matching HBA-RL reference, Welch t on seed means) |
| Repo | env/, agents/, baselines/, configs/ (YAML, `--config`), scripts/eval_all.py, `reproduce.sh --quick` = evaluation from checkpoints, reproduction log with run times |
| Figures | Fig. 1 redrawn from the code; Fig. 2 and Fig. 5 dropped; Fig. 3/4 per spec; panel letters, captions generated |


## Revision 1 (final run)
- Full retraining and evaluation executed on Kaggle CPU in three parts (see README, `notebooks/`); 10 training seeds per agent.
- `.reshape(-1)` replaces `.squeeze()` in `agents/hrl_agent.py` and `agents/flat_ppo.py` (identical numerics; removes a single-job warning).
- `scripts/make_tables.py::table_r6`: fixed the reference logic for ablation comparisons.
- `scripts/stats.py::table_vs_heuristics`: heuristics are now compared with HBA-RL at the same arrival probability and the same episode seeds (the earlier version mixed nominal-load HBA-RL with heavier-load heuristics).
- requirements.txt pins the versions used on Kaggle.


## Revision 1, ABL-4 matched Flat PPO
- Added matched Flat PPO at arrival probability 0.6 and 0.9 (Part 3 log: docs/reproduction_log_part3_abl4.txt).
- Fixed table_vs_heuristics so a method is paired with heuristics at the same load; added R3c (matched vs heuristics).
- Result: matched Flat PPO >= HBA-RL under load on Criteo (+4.0%, +2.2%), no difference on synthetic.

## Repair step 1 (branch repair-step1)
- Subgoal: one-hot code of the sampled (argmax at evaluation) priority, resource and SLA actions; the strategic heads now change the micro actions. `tests/test_wiring.py`.
- Allocation Option A: no allocation output in any agent; every job runs at full allocation. `--legacy-alloc-output` rebuilds the v1.2-submission networks.
- Positive control: `--random-routing --tag random_routing` (uniform random node, no routing loss).
- `scripts/eval_all.py` passes `--random-routing` and `--legacy-alloc-output` on re-evaluation.
- `scripts/run_step1.py`: parallel training runner for the 5-node rerun. `scripts/step1_readout.py`: the pre-committed reading (form sections B and C), committed before any rerun result.

## Repair step 2, day 1 (branch repair-step2)
- Supervisor's Step 2 pack added unchanged (docs/STEP2_PACK.md lists the files): scripts/close_step1.sh, scripts/tost_ci.py, data/make_alibaba_workload.py, env/event_scheduler.py, tests/test_event_env.py, scripts/time_budget.py, scripts/check_numbers.py, scripts/check_submission.py.
- scripts/export_step1_per_seed.py: Step 1 per-seed profit (outputs/step1_per_seed.csv) for the close-out.
- scripts/make_v1_quantiles.py: 101-point quantile table of the Criteo value distribution (training split), the released replacement for raw rows (decision D2).
- scripts/allocation_check.py: reads the allocation option from the built networks; appended to the close-out log because the source check reads a default value.

## Repair step 2, build 1 (branch repair-step2)
- env/event_scheduler.py: optional job expiry (expire_fn; off by default, so the supervisor's tests are unchanged) and a penalty field on Job.
- env/alibaba_env.py: the Step 1 profit formula on the event simulator (revenue on time, pro-rata late penalty capped at the full penalty, full penalty on expiry, node cost per hour x run hours), trace windows and evaluation windows.
- data/make_alibaba_workload.py: an empty plan_gpu counts as 0 GPUs (trace README); jobs with a task missing CPU or memory are dropped whole. Option in the settings file.
- data/get_alibaba_trace.sh: downloads the three tables and checks them against the README SHA-256 values.
- config/step2_settings.json: every setting the trace does not fix, UNCONFIRMED until the supervisor answers; full runs refuse to start until then.
- config/step2_run_matrix.json: the 230-run matrix (guide 5.1).
- agents/event_agents.py: HBA-RL, Flat PPO (matched / unmatched), ABL-3, random routing on the two decision points.
- baselines/event_heuristics.py: the eight heuristics on the two decision points.
- scripts/train_event.py, scripts/eval_event_heuristics.py, scripts/run_step2.py, scripts/make_timings.py.
- tests/test_event_profit.py (no torch) and tests/test_event_agents.py (torch, run on Kaggle).
