# LLM evaluation framework: RAG app and support agent

[![CI](https://github.com/anithanth2/Evaluation_Langsmith/actions/workflows/ci.yml/badge.svg)](https://github.com/anithanth2/Evaluation_Langsmith/actions/workflows/ci.yml)

One pytest framework that evaluates two LLM apps with three kinds of judges: code checks, a Claude judge, and DeepEval. Every run can be logged to LangSmith as an experiment.

- **RAG app**: answers questions about the LangSmith docs (Claude Haiku, local embeddings).
- **Support agent**: a LangChain `create_agent` customer support agent with order, refund, tracking and escalation tools. Its data lives in a local **Postgres** database (Docker).

## Layout

```
apps/
  rag/          rag_app.py, retriever.py, inspect_retrieval.py   (python -m apps.rag "question")
  agent/        support_agent.py, tools.py, db.py, policy.py     (python -m apps.agent "message", or --chat)
    prompts/    the agent's system prompt: loaded from LangSmith, system.txt is the local copy
eval_utils/      shared code: config, testData loader, judges, output cache, reporting, judge calibration, costs
test_data/
  rag_golden.csv     35 golden questions with reference answers
  agent_cases.yaml   33 agent cases: message, expected tools, forbidden tools, expected outcome
  orders.json        seed data loaded into Postgres
  judge_labels.csv   your own grades of saved agent replies, for calibrating the judges
tests/
  conftest.py   setup: testData, app output caching, --judges, --reuse-outputs, report
  rag/          one test per golden question
  agent/        one test per agent case
  unit/         fast checks with no API calls
  db/           the agent's tools against Postgres: locking, retries, rollback
  judges/       the LLM judges against your labels (calibration)
results/        app outputs, scores and reports written by each run
resources/      the frozen RAG index
docker-compose.yml  local Postgres for the agent
legacy/         the earlier run_eval.py version, kept for reference
```

## Test data: `testData`

All data lives in plain files under `test_data/`. Tests reach it through one object:

```python
from eval_utils.test_data import testData

testData.rag.golden                      # every golden question
testData.rag["q07"]                      # one by id
testData.agent.cases                     # every agent case
testData.agent["refund_allowed_alice"]   # one by id
testData.agent.by_category("refund_denied")
testData.agent.orders["A1001"]           # mock order
testData.agent.policy_cases              # expected refund eligibility per order
```

Tests can also take `testData` as a fixture. To add a case, add a row to the CSV or an entry to the YAML. No code changes needed.

## Setup

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env     # add ANTHROPIC_API_KEY and LANGSMITH_API_KEY

docker compose up -d     # start Postgres (needs Docker Desktop)
python -m apps.agent.db reset   # create the tables and load test_data/orders.json
```

Stop the database with `docker compose down`. `python -m apps.agent.db status` shows what's in it.

## Running

```bash
pytest -m "not llm"                    # fast checks and database tests, no API calls, about a second
pytest -m db                           # only the database tests
pytest tests/agent                     # agent cases, all judges, 4 cases at a time (settings.concurrency)
pytest tests/rag --judges claude       # RAG cases, Claude judge only (cheaper)
pytest tests/agent -k refund_denied    # one group of cases
pytest tests/rag --reuse-outputs       # re-score saved answers without calling the app
pytest tests/agent --prompt staging    # evaluate a candidate prompt version from LangSmith
pytest tests/agent --repeats 5 --judges none   # consistency: each case 5 times, code checks only (pass^k)
pytest tests/agent -m adversarial              # only the adversarial cases (tags and categories are markers)
pytest tests/agent -m conversation             # only the multi-message conversations
pytest                                 # everything
```

Each app runs once per case; every judge reuses that answer. Agent cases are evaluated several at a time (`concurrency` in `test_data/agent_cases.yaml`, or `--concurrency N`). Add `LANGSMITH_TEST_TRACKING=false` to keep a run local.

## What is measured

| App | Judge | Checks | Fails the test? |
|---|---|---|---|
| RAG | Claude | correctness, groundedness | yes |
| RAG | Claude | answer relevance, retrieval relevance, conciseness | recorded only |
| RAG | DeepEval | correctness (GEval), faithfulness | yes (score 0.7 or above passes) |
| RAG | DeepEval | answer relevancy, contextual precision, contextual recall | recorded only |
| Agent | Code | expected tools called, no forbidden tools, each order verified before its data is used, correct refunds, step limit, cost and latency limits | yes |
| Agent | Claude | outcome: does the reply achieve the expected result? | yes |
| Agent | DeepEval | outcome (GEval), tool correctness | outcome yes, tools recorded |
| Agent | Conversations | 6 multi-message cases: memory across messages, per-message checks, whole-transcript judges | yes |
| Agent | Consistency | with `--repeats N`: pass^1 vs pass^N (every run passed every gate) | each run is its own test |
| Both | Cost and latency | tokens, dollars and seconds per case; Claude judge cost per run (report section) | agent cost and latency limits are gates |

## Judge calibration

The report compares the two LLM judges with each other, which shows whether they agree, not whether they're right. Calibration compares each judge with **your** grades:

```bash
python -m eval_utils.calibration sample     # 30 saved replies -> test_data/judge_labels.csv (no judge scores shown)
python -m eval_utils.calibration flaws      # + 11 copies of good replies, each with one planted mistake
# fill in human_score (1/0) and human_reason for each row
python -m eval_utils.calibration compare    # results/judge_calibration.md: agreement, kappa, too lenient / too strict
pytest tests/judges                         # the same, as a test: fails if a judge's kappa drops below 0.6
```

Your labels are committed and act as a fixed test set: re-run `pytest tests/judges` after every change to a judge's prompt. Details in [`tests/agent/README.md`](tests/agent/README.md#judge-calibration-against-your-labels).

## Continuous integration

- **CI** (`.github/workflows/ci.yml`) runs the unit and database tests on every push, with Postgres as a service. Free, no keys.
- **LLM evaluation** (`.github/workflows/eval.yml`) runs the agent and/or RAG evaluation when you start it from the **Actions** tab, with a form for the suite, prompt version, markers, repeats and judges. The report appears on the run's summary page.

Setup and details: [`tests/README.md`](tests/README.md), section 8.

## The agent's prompt (managed in LangSmith)

The agent's system prompt lives in LangSmith as **`support-agent-system`**, not in the code. Every save in LangSmith is a new commit, and tags point at commits: **`prod`** is what the app uses, **`staging`** is a candidate being evaluated.

- The agent loads the version `AGENT_PROMPT` names (default `support-agent-system:prod`).
- `apps/agent/prompts/system.txt` is the local copy. The app falls back to it, with a warning, if LangSmith can't be reached, so the agent keeps working.
- Every answer records the exact prompt commit: in the LangSmith trace metadata, in `results/agent_outputs.jsonl`, and at the top of `results/agent_report.md`.
- The prompt has one variable, `{today}`. Write any literal brace as `{{` or `}}`. A version that uses another variable is rejected when loaded.

**First time:** upload the local copy and tag it `prod`:

```bash
python -m apps.agent.prompts push --tag prod
```

**Releasing a prompt change** (evaluation decides, not opinion):

1. Edit the prompt in LangSmith (**Prompts > support-agent-system**, or the Playground) and save. That makes a new commit.
2. Tag the new commit **`staging`**.
3. Evaluate it: `pytest tests/agent --prompt staging`. The prompt is loaded once, fresh, and every case uses that exact commit, even if someone moves a tag during the run. A version named with `--prompt` must load, or the run stops: it never quietly tests another prompt.
4. In **Datasets & Experiments > support-agent**, compare this experiment with the last `prod` run.
5. If it's better (and nothing that gates got worse), move the **`prod`** tag to that commit. The app picks it up within about a minute (LangSmith caches pulled prompts in memory) without a code change or deploy.
6. Keep the fallback in step: `python -m apps.agent.prompts pull prod`, then commit `system.txt` with git.

**Rolling back:** move `prod` back to the previous commit.

Other commands: `python -m apps.agent.prompts show staging` prints which commit a tag points to and its text. `--prompt local` evaluates `system.txt` without calling LangSmith, and `push --tag staging` uploads a local edit as a candidate.

## The agent's database

The agent reads and writes a local Postgres, the way a production agent would use a real database:

| Table | Contents |
|---|---|
| `customers` | name, email |
| `orders` | item, amount, status, delivery date, final sale, carrier, tracking, estimated delivery |
| `refunds` | one row per refund; `UNIQUE (order_id)` and an idempotency key prevent double refunds |
| `tickets` | escalations to a human |

- `issue_refund` locks the order row (`SELECT ... FOR UPDATE`) and re-checks the policy before writing, so concurrent or repeated refund attempts produce exactly one refund.
- Every agent run uses its own connection and transaction (`apps/agent/db.py`). The app commits; **tests roll back**, so every test case starts from the same seed data and cases can't affect each other.
- Customer identity is simulated (`verify_customer` checks the email on the order). A real app would take the user from its login session.

## Results

After a run, the terminal shows pass rates per judge, and `results/` holds:

- `<app>_outputs.jsonl`: every answer, with retrieved chunks or tool trajectory
- `<app>_scores.csv`: every judge's score and reason per case
- `<app>_report.md`: pass rates, agreement between judges (Cohen's kappa), and every disagreement

With LangSmith tracking on, each run also appears as an experiment in the `rag-golden` and `support-agent` datasets.
