# Step 1 close-out and Step 2 pack

Copy each file into the same path in the HBA-RL repository. Commit them before you use them.

| File | Use |
|---|---|
| scripts/close_step1.sh | Day 1. Runs the wiring tests, reads the allocation option from the code, runs the equivalence check. Writes logs/step1_closeout.txt. |
| scripts/tost_ci.py | Equivalence check with the 2% margin. Cross-check for equivalence.py. Needs a per-seed CSV (dataset, agent, seed, profit). |
| data/make_alibaba_workload.py | Builds jobs, node sets, load factors, train and test windows and value columns V1 to V3 from the Alibaba trace. Run once and commit the config. |
| env/event_scheduler.py | Event-driven simulator with two decision points (ROUTE and PICK), masks, vectors and the Credit helper. |
| tests/test_event_env.py | Six tests for the simulator. All must pass. |
| scripts/time_budget.py | Sets training decisions per run from timing runs (equal at every cluster size). |
| scripts/check_numbers.py | Lists manuscript numbers that no output file contains. |
| scripts/check_submission.py | Pre-submission report: banned words, placeholders, abstract length, keywords, sections, citations, spelling. |

Before you run the loader: open env/event_scheduler.py and port the profit formula of the
current environment into default_reward. Copy the slack range from the current environment
into --slack-low and --slack-high.

Install: pip install pandas numpy scipy python-docx pytest
