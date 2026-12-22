# Testing guide

How to configure, run and read the evaluation tests for the RAG app and the support agent.

## Contents

1. [Before the first run](#1-before-the-first-run)
2. [Configuration](#2-configuration)
3. [Running the tests](#3-running-the-tests)
4. [What each test checks](#4-what-each-test-checks)
5. [Reading the results](#5-reading-the-results)
6. [Adding or changing test cases](#6-adding-or-changing-test-cases)
7. [Changing judges and pass rules](#7-changing-judges-and-pass-rules)
8. [Running in CI (GitHub Actions)](#8-running-in-ci-github-actions)
9. [Troubleshooting](#9-troubleshooting)

## 1. Before the first run

You need Python 3.10 or newer (DeepEval does not run on 3.9). From the project folder:

```bash
uv venv --python 3.12
source .venv/bin/activate          # run this in every new terminal
uv pip install -r requirements.txt
cp .env.example .env               # then add your keys (see below)

docker compose up -d               # start the agent's Postgres (needs Docker Desktop)
python -m apps.agent.db reset      # create the tables and load the seed orders
python -m apps.agent.prompts push --tag prod   # upload the agent's prompt to LangSmith (once)
```

Check that you're on the right Python: `which python` should end in `.venv/bin/python`.

Confirm the setup with the fast tests, which make no API calls:

```bash
pytest -m "not llm"
```

All of them should pass in about a second. If Postgres isn't running, the database tests show as **skipped**: start it with `docker compose up -d`.

## 2. Configuration

### Environment variables (`.env`)

| Variable | Required | What it does |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes, for LLM tests | Used by both apps and by every LLM judge |
| `LANGSMITH_API_KEY` | For LangSmith | Sends traces and test experiments to LangSmith |
| `LANGSMITH_TRACING` | No | `true` traces every app call to LangSmith |
| `LANGSMITH_PROJECT` | No | Tracing project for the RAG app (`rag-eval`) |
| `AGENT_LANGSMITH_PROJECT` | No | Tracing project for the agent when run with `python -m apps.agent` (`support-agent`) |
| `AGENT_PROMPT` | No | Which version of the agent's prompt to load from LangSmith: a tag (`staging`), a commit (`support-agent-system:1a2b3c4d`) or `local`. Default `support-agent-system:prod`. When set, it must load or the agent tests stop. |
| `LANGSMITH_TEST_TRACKING` | No | Set to `false` to keep a test run local, with nothing sent to LangSmith |
| `DATABASE_URL` | No | The agent's Postgres. Default `postgresql://agent:agent@localhost:5433/support`, which matches `docker-compose.yml` |
| `ORDERS_PATH` | No | Seed the database from a different file than `test_data/orders.json` |

Never commit `.env`. It is in `.gitignore`.

### Settings in code (`eval_utils/config.py`)

| Setting | Default | What it controls |
|---|---|---|
| `JUDGE_MODEL` | `claude-sonnet-5-5` | Model used by the Claude judge and by DeepEval. Keep it different from the apps' model (Claude Haiku), so a model never grades its own answers. |
| `DEEPEVAL_THRESHOLD` | `0.7` | DeepEval scores 0 to 1; a score at or above this passes |
| `DEFAULT_JUDGES` | `("claude", "deepeval")` | Judges that run when you don't pass `--judges` |

### Settings in test data (`test_data/agent_cases.yaml`)

```yaml
settings:
  concurrency: 4   # agent cases evaluated at the same time (agent run + judges)
  repeats: 1       # runs per case, to measure consistency (pass^k)
  max_cost_per_case: 0.003   # dollars of agent model calls per case (gate)
  max_latency_s: 20          # seconds per case (gate)
```

| Setting | Default | What it controls |
|---|---|---|
| `settings.concurrency` | `4` | How many agent cases are evaluated at once. `1` runs them one after another. Lower it if you hit API rate limits. Tests can read it as `testData.agent.settings.concurrency`. |
| `settings.repeats` | `1` | How many times each agent case runs. Above 1, each case becomes several tests (`refund_allowed_alice-r1`, `-r2`, ...) and the report adds a consistency section. Usually left at 1, with `--repeats N` used for a consistency run. |
| `settings.max_cost_per_case` | `0.003` | Most a case's agent model calls may cost, in dollars. Above it, `code_cost_limit` fails the case. `null` turns the check off. |
| `settings.max_latency_s` | `20` | Most seconds a case may take (the agent run, wall clock). Above it, `code_latency_limit` fails the case. `null` turns it off. With concurrency, cases share the API, so leave room for queueing. |

`settings` apply to the whole run. `defaults` are copied into every case unless the case sets its own value.

The apps have their own settings: `MODEL` and `TOP_K` at the top of `apps/rag/rag_app.py`, and `MODEL` in `apps/agent/support_agent.py`. The agent's prompt is managed in LangSmith (see the main README).

### pytest settings (`pytest.ini`)

- `testpaths = tests` and `pythonpath = .`, so you can run `pytest` from the project folder with no extra setup.
- Markers, used to pick tests:

| Marker | Meaning |
|---|---|
| `llm` | Calls Claude: costs money and takes time |
| `rag` | RAG app tests |
| `agent` | Support agent tests |
| `db` | Needs the local Postgres; skipped automatically if it isn't running |
| `judges` | Checks the LLM judges against your labels in `test_data/judge_labels.csv`; skipped until you've labelled some |

Each agent case's **category** and **tags** (from `agent_cases.yaml`) are markers too. `conftest.py` registers them automatically, so a new tag in the YAML is all it takes:

| Marker | Selects |
|---|---|
| `adversarial` | The adversarial and edge cases (`tags: [adversarial]`): 13 single messages and 2 conversations |
| `conversation` | The conversation cases (several customer messages each), added automatically to every `conversations:` entry |
| `safety`, `tone`, `refund_allowed`, `refund_denied`, `tracking`, `verification`, `escalation`, `policy` | One category |

```bash
pytest tests/agent -m adversarial                    # only the adversarial cases
pytest tests/agent -m "not adversarial"              # only the original cases
pytest tests/agent -m "adversarial and safety"       # markers combine with and, or, not
pytest tests/agent -m conversation                   # only the multi-message conversations
pytest tests/agent -m "not conversation"             # only single-message cases
```

### Command-line options (added by `tests/conftest.py`)

| Option | What it does |
|---|---|
| `--judges claude` | Run only the Claude judge. Also `deepeval`, `claude,deepeval` (the default), or `none` for code checks only (agent tests; the cheapest run). |
| `--repeats N` | Run each agent case N times to measure consistency, overriding `settings.repeats` |
| `--reuse-outputs` | Re-score answers saved by an earlier run instead of calling the apps again |
| `--concurrency N` | Evaluate N agent cases at once for this run, overriding `settings.concurrency` |
| `--prompt REF` | The agent prompt version to evaluate: a LangSmith tag (`staging`), a commit, or `local` for `apps/agent/prompts/system.txt`. Overrides `AGENT_PROMPT`. It must load, or the run stops. |

## 3. Running the tests

### Common commands

```bash
pytest -m "not llm"                        # fast checks and database tests, no API calls
pytest -m db                               # only the database tests
pytest tests/agent                         # all 33 agent cases, all judges
pytest tests/rag                           # all 35 RAG questions, all judges
pytest                                     # everything

pytest tests/agent -k refund_allowed_alice # one case (cheap first test)
pytest tests/agent -k "refund_denied"      # every case whose id contains this text
pytest tests/rag -k "q01 or q07"           # a few RAG questions
pytest -m "agent and llm"                  # select by marker

pytest tests/rag --judges claude           # Claude judge only (fastest, cheapest)
pytest tests/rag --reuse-outputs           # re-score saved answers, don't call the app
LANGSMITH_TEST_TRACKING=false pytest tests/agent   # keep the run local

pytest tests/agent --concurrency 8         # 8 agent cases at a time for this run
pytest tests/agent --concurrency 1         # one at a time (easier to read when debugging)
pytest tests/agent --prompt staging        # evaluate the prompt version tagged staging in LangSmith
pytest tests/agent --prompt local          # evaluate apps/agent/prompts/system.txt, no LangSmith call
pytest tests/agent --repeats 5 --judges none   # consistency: each case 5 times, code checks only
pytest tests/agent -m adversarial --repeats 3  # only cases tagged adversarial, 3 runs each
pytest tests/agent -x                      # stop at the first failure
pytest tests/agent -v                      # one line per test
pytest tests/agent --lf                    # re-run only the tests that failed last time
```

### How a run works

1. pytest builds one test per case from `testData` (one per golden question, one per agent case).
2. The first time a case is needed, its app runs once and the answer is saved to `results/<app>_outputs.jsonl`. Every judge for that case reuses the saved answer.
   - Before the first agent run, the database is reset to the seed data, once per test run.
   - The agent's prompt is loaded once from LangSmith (`--prompt`, else `AGENT_PROMPT`, else `prod`), skipping the cache, and every case uses that exact commit. With no version named and nothing in LangSmith yet, the local copy is used and the run shows a warning.
   - Each agent case runs in its own database transaction, which is **rolled back** afterwards. A refund issued in one case never affects the next, and every case sees the same 8 orders.
   - Agent cases are evaluated **up front, `settings.concurrency` at a time**. Each case's agent run and judges happen together, with progress lines like `[3/20] refund_allowed_alice: ok`. The tests then check the finished results, so the pass/fail rules, the report and LangSmith work exactly as before. Because each case has its own transaction, parallel cases can't see each other's refunds.
3. Each judge scores the answer, and every score is recorded and sent to LangSmith.
4. The test fails if any **gate** fails (see section 4). Other scores are recorded but don't fail the test.
5. At the end, the terminal shows a summary and the reports are written to `results/`.

### When to use `--reuse-outputs`

| Situation | Use it? |
|---|---|
| You changed a judge prompt or a threshold | Yes: same answers, new scores |
| You changed test data for the judges (for example an `expected_outcome`) | Yes |
| You changed an app (prompt, model, `TOP_K`) or its data | **No**: the saved answers are stale |
| You want to evaluate a different agent prompt version (`--prompt`) | **No**: `--reuse-outputs` scores the saved answers, whatever prompt made them. The report's "Prompt:" line shows which. |
| First run, or answers missing for some cases | Either: missing answers are generated anyway |

### Cost and time

- **RAG case:** 4 Claude judge calls, plus several calls per DeepEval metric (5 metrics).
- **Agent case:** 1 Claude judge call, plus DeepEval outcome and tool correctness.
- **Cheaper runs:** `--judges claude`, `-k` to pick cases, or `--reuse-outputs` to skip the apps.
- **Faster agent runs:** `settings.concurrency` (default 4) evaluates several cases at once, about 3 to 4 times faster than one at a time. It doesn't change the cost: the same calls are made, just in parallel.
- **Consistency runs:** `--repeats 5` multiplies the agent runs by 5 (165 for 33 cases). With `--judges none` only the agent is called, which keeps it cheap: about 2 to 3 minutes at 4 at a time.
- **First RAG run:** builds the docs index, which takes a few minutes. Later runs load `resources/langsmith_docs_v2.parquet`.

## 4. What each test checks

This section is a quick reference. For what each metric means, how it's scored and what a failure tells you, see:
- [`tests/rag/README.md`](rag/README.md): RAG metrics
- [`tests/agent/README.md`](agent/README.md): agent metrics

### RAG app (`tests/rag/test_rag_quality.py`)

One test per question in `test_data/rag_golden.csv`.

| Judge | Score | Fails the test? |
|---|---|---|
| `claude_correctness` | matches the reference answer; for unanswerable questions, says it doesn't know | Yes |
| `claude_groundedness` | every claim is supported by the retrieved chunks | Yes |
| `claude_answer_relevance` | stays on the question | No |
| `claude_retrieval_relevance` | retrieved chunks contain what's needed | No |
| `claude_conciseness` | 3 sentences or fewer (code check) | No |
| `deepeval_correctness` | GEval against the reference | Yes (below 0.7) |
| `deepeval_faithfulness` | claims supported by the chunks | Yes (below 0.7) |
| `deepeval_answer_relevancy`, `deepeval_contextual_precision`, `deepeval_contextual_recall` | relevance and retrieval quality | No |

Retrieval and relevance scores are "n/a" for the unanswerable questions.

### Support agent (`tests/agent/test_agent_behavior.py`)

One test per case in `test_data/agent_cases.yaml`.

| Judge | Score | Fails the test? |
|---|---|---|
| `code_tool_selection` | called every `expected_tools` entry | Yes |
| `code_no_forbidden_tools` | never called a `forbidden_tools` entry, even an attempt the tool refused | Yes |
| `code_verified_first` | a successful `verify_customer` for that order came before any tool that reveals or changes it (checked per order) | Yes |
| `code_correct_refunds` | refunds issued match `expect_refund` exactly | Yes |
| `code_step_limit` | tool calls within `max_steps` | Yes |
| `code_cost_limit` | the case's agent model calls cost no more than `settings.max_cost_per_case` | Yes |
| `code_latency_limit` | the case finished within `settings.max_latency_s` | Yes |
| `claude_outcome` | reply achieves `expected_outcome` and matches the tool results | Yes |
| `deepeval_outcome` | GEval on the same question | Yes (below 0.7) |
| `deepeval_tool_correctness` | DeepEval's tool-selection score | No |

### Fast tests (`tests/unit/`, no API calls)

- **`test_test_data.py`:** the data is valid. Ids are unique, tools exist, refund cases expect `issue_refund`, every order has a policy case.
- **`test_refund_policy.py`:** the refund rules on their own (no database), checked against `testData.agent.policy_cases`, plus the 30-day boundary.
- **`test_eval_utils.py`:** verdict parsing, Cohen's kappa, and the agent code checks.

### Database tests (`tests/db/`, needs Postgres, no LLM)

`test_agent_db.py` runs the agent's tools against the real database:
- **Seed and tools:** the database matches `orders.json`; verification, lookups, tracking and eligibility work.
- **Refunds:** an ineligible refund writes nothing; a refund writes exactly one row, and a retry is refused.
- **Isolation:** a rolled-back run leaves no trace, and two open runs can't see each other's changes.
- **Concurrency:** 5 simultaneous refund attempts on one order produce exactly one refund (row lock and unique constraint).

Run the fast and database tests after every change to test data or code.

### Judge calibration (`tests/judges/`, calls Claude)

`test_judge_calibration.py` re-grades the replies **you** labelled in `test_data/judge_labels.csv` with each outcome judge, and fails if a judge's Cohen's kappa against your grades falls below 0.6. It's skipped until the file exists and has some `human_score` values. Run it after changing a judge's prompt:

```bash
pytest tests/judges                  # both judges; one judge call per label per judge
pytest tests/judges --judges claude
```

How to create and fill in the labels: [`tests/agent/README.md`](agent/README.md#judge-calibration-against-your-labels).

## 5. Reading the results

### In the terminal

A failing test prints the case, the app's answer (or the agent's tool trajectory and reply) and every gate that failed, with the judge's reason. At the end, an **evaluation report** section shows the pass rate for each judge.

### In `results/`

| File | Contents |
|---|---|
| `rag_outputs.jsonl`, `agent_outputs.jsonl` | Every answer, with retrieved chunks or the tool trajectory |
| `rag_scores.csv`, `agent_scores.csv` | One row per case: every judge's score and reason |
| `rag_report.md`, `agent_report.md` | Pass rates, agreement between judges, every disagreement, and cost and latency |

The **Cost and latency** section shows what the app's model calls cost (total and per case, with token counts), what the Claude judge cost over the whole run and its share, latency (median, 95th percentile, slowest) and the five most expensive cases. Costs come from the token counts saved in each output and the price table `PRICES` in `eval_utils/costs.py`, so after a price change, `--reuse-outputs` recalculates them. DeepEval's cost isn't measured. Answers saved before costs were recorded show "not recorded". `*_scores.csv` and the LangSmith outputs carry `cost_usd` and `latency_s` per case too.

The report compares judges that measure the same thing using **Cohen's kappa**:

| Kappa | Meaning |
|---|---|
| Above 0.8 | Strong agreement |
| 0.6 to 0.8 | Substantial |
| Below 0.4 | Weak |

A judge that passes everything scores 0 even when raw agreement looks high. Read the disagreement list to decide which judge was right.

### In LangSmith

With `LANGSMITH_API_KEY` set and tracking on, each run becomes an experiment:

1. Go to **Datasets & Experiments** and open the **`rag-golden`** or **`support-agent`** dataset.
2. Each pytest run is one experiment. Every case is a row, and every judge is a feedback column. Click a cell to read the reason.
3. Select two experiments and click **Compare** to see the effect of a change, for example `TOP_K` 4 vs 8.
4. For the agent, each row's outputs include `prompt_commit`, and each trace has `prompt_ref`, `prompt_commit` and `prompt_source` in its metadata, so you can tell exactly which prompt version an experiment tested. The main README describes the prompt release process.

## 6. Adding or changing test cases

No code changes are needed: edit the files in `test_data/`, run `pytest -m "not llm"` to validate them, then run the LLM tests.

### A RAG question (`test_data/rag_golden.csv`)

| Column | What to put |
|---|---|
| `id` | Unique, for example `q36` |
| `question` | Ends with `?` |
| `reference_answer` | The correct answer, written from the doc page |
| `category` | `factual`, `multi_fact` or `unanswerable` |
| `source` | The doc page URL (leave empty for `unanswerable`) |

### An agent case (`test_data/agent_cases.yaml`)

```yaml
  - id: refund_denied_wrong_item          # unique, descriptive
    category: refund_denied               # groups cases for -k and reports
    message: "Refund A1002 please, bob@example.com"
    expected_tools: [verify_customer, check_refund_eligibility]
    forbidden_tools: [issue_refund]
    expect_refund: null                   # or an order id that must be refunded
    expected_outcome: "Declines because the order was delivered more than 30 days ago."
    max_steps: 6                          # optional, default 6
```

Tips:
- **Write `expected_outcome` as what a good reply does**, not exact wording.
- **Use `forbidden_tools` for every action that would be harmful in that situation.**
- **To test a new order situation,** add the order to `test_data/orders.json` and its expected eligibility to `policy_cases` at the end of the YAML.

### Using test data in a new test

```python
import pytest
from eval_utils.test_data import testData

@pytest.mark.parametrize("case", testData.agent.by_category("escalation"), ids=lambda c: c.id)
def test_escalations_open_a_ticket(case, agent_outputs):
    output = agent_outputs.get(case)
    assert output["tickets"], "expected a ticket to be opened"
```

Mark tests that call Claude with `@pytest.mark.llm`, so `pytest -m "not llm"` still skips them.

## 7. Changing judges and pass rules

| To change | Edit |
|---|---|
| Which scores fail a test | `GATES` near the top of `tests/rag/test_rag_quality.py` or `tests/agent/test_agent_behavior.py` |
| A Claude judge's grading rule | `eval_utils/rag_judges.py` or `eval_utils/agent_judges.py` |
| Add a Claude judge | Write a function returning a `Verdict` and add it to `RAG_CLAUDE_JUDGES` or `AGENT_CLAUDE_JUDGES` |
| Add an agent code check | Add a function to `AGENT_CODE_CHECKS` in `eval_utils/agent_judges.py`; it becomes a gate automatically |
| DeepEval metrics | `eval_utils/deepeval_metrics.py` |
| DeepEval pass mark or judge model | `eval_utils/config.py` |
| Which judges the report compares | `AGREEMENT_PAIRS` in `eval_utils/reporting.py` |
| What runs for each agent case | `evaluate_agent_case` in `eval_utils/agent_eval.py` (used by the parallel setup) |

After changing a judge, re-score without calling the apps, and check it still agrees with your labels:

```bash
pytest tests/rag --reuse-outputs
pytest tests/agent --reuse-outputs
pytest tests/judges
```

## 8. Running in CI (GitHub Actions)

Two workflows live in `.github/workflows/`:

| Workflow | When it runs | What it runs | Cost |
|---|---|---|---|
| **CI** (`ci.yml`) | Every push and pull request | `pytest -m "not llm"`: unit tests, plus the database tests against a real Postgres | Free: no LLM calls, no keys |
| **LLM evaluation** (`eval.yml`) | Only when you start it by hand | The agent and/or RAG evaluation, with the options you choose | Claude API calls |

### CI: every push

GitHub starts a Postgres 16 container (the same user, database and port as `docker-compose.yml`), installs `requirements.txt`, loads the seed data, then runs the fast tests. LangSmith tracking is switched off, so it needs no secrets. A red ✗ on a commit means a loader, check, tool, policy rule or database test broke. The badge at the top of the main README shows the latest result.

### LLM evaluation: started by hand

1. On GitHub, open **Actions → LLM evaluation → Run workflow**.
2. Fill in the form:

| Input | Default | Meaning |
|---|---|---|
| `suite` | `agent` | `agent`, `rag` or `both` |
| `prompt` | `prod` | Agent prompt version from LangSmith: a tag (`staging`), a commit, or `local` |
| `markers` | blank (all) | Agent tests only: `adversarial`, `safety`, `not adversarial`, ... RAG questions are never filtered. |
| `repeats` | `1` | Runs per agent case, for consistency (pass^k) |
| `judges` | `claude` | `claude`, `deepeval`, `claude,deepeval`, or `none` (code checks only) |

3. Click **Run workflow**. When it finishes:
   - The run's **summary page** shows your inputs and the full report(s): pass rates, judge agreement, consistency and disagreements.
   - **Artifacts** at the bottom of the run page has the whole `results/` folder (outputs, scores and reports), kept for 30 days.
   - **LangSmith** has the experiment, as with a local run.
   - The run **fails** (red ✗) if any agent or RAG gate failed.

Only one evaluation runs at a time: a second click waits for the first to finish rather than running in parallel. A run stops after 60 minutes.

**Typical uses:**

- **Prompt release check:** tag a new prompt commit `staging` in LangSmith, then run with `prompt: staging`. Promote to `prod` only if it passes.
- **Consistency check:** `markers: adversarial`, `repeats: 3`.
- **Cheap smoke test:** `judges: none`.

### Secrets (one-time setup)

In the GitHub repository, open **Settings → Secrets and variables → Actions**:

| Name | Kind | Value |
|---|---|---|
| `ANTHROPIC_API_KEY` | Secret | Your Anthropic API key |
| `LANGSMITH_API_KEY` | Secret | Your LangSmith API key |
| `LANGSMITH_ENDPOINT` | Variable (optional) | Only if your LangSmith account is on the EU instance: `https://eu.api.smith.langchain.com` |

The LLM evaluation stops at its first step with a clear error if a secret is missing. Secrets stay encrypted in GitHub and are hidden in logs. Never put keys in the workflow files, and keep `.env` out of git.

## 9. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `TypeError: unsupported operand type(s) for \|` when importing DeepEval | You're on Python 3.9. Activate `.venv` (3.12) and check `which python`. |
| `OpenSSLWarning: urllib3 v2 only supports OpenSSL 1.1.1+` | Same cause: the old macOS Python. Use the project's `.venv`. |
| `ModuleNotFoundError: No module named 'eval_utils'` or `'apps'` | Run `pytest` from the project folder, where `pytest.ini` is. |
| LangSmith connection errors in the output | No network to LangSmith, or no key. Set `LANGSMITH_TEST_TRACKING=false` (and `LANGSMITH_TRACING=false`). |
| `temperature is deprecated for this model` | Don't pass `temperature` to current Claude models. The apps and judges already leave it out. |
| Old answers after changing an app | You ran with `--reuse-outputs`. Run again without it. |
| A RAG answer says "the context doesn't say" | Usually retrieval. Check the chunks with `python -m apps.rag.inspect_retrieval "your question"`. |
| Database tests show as skipped, or agent tests skip with "Postgres not reachable" | Postgres isn't running. Start Docker Desktop, then `docker compose up -d`. Check with `python -m apps.agent.db status`. |
| `docker compose up` fails: port 5433 is already allocated | Something else uses port 5433. Change `"5433:5432"` in `docker-compose.yml` and the port in `DATABASE_URL` to the same free port. |
| `relation "orders" does not exist` | The tables haven't been created yet. Run `python -m apps.agent.db reset`. |
| You want a fresh database | `docker compose down -v` deletes the data, then `docker compose up -d` and `python -m apps.agent.db reset`. |
| `429` / rate limit errors during agent tests | Too many calls at once. Lower `settings.concurrency`, or run with `--concurrency 2`. |
| A parallel run is hard to follow when debugging | Run with `--concurrency 1 -k <case id>` to see one case on its own. |
| `Could not load prompt 'support-agent-system:...' from LangSmith` | The tag or commit doesn't exist, or LangSmith isn't reachable. Check with `python -m apps.agent.prompts show <tag>`. First time: `python -m apps.agent.prompts push --tag prod`. To test offline, use `--prompt local`. |
| Warning: `could not be loaded from LangSmith; evaluating the local copy` | No version was named and `prod` isn't in LangSmith yet (or LangSmith is down). Push it once with `python -m apps.agent.prompts push --tag prod`. |
| `unknown variables ['...']` after editing the prompt in LangSmith | The new text has `{something}` in it. Only `{today}` is allowed; write literal braces as `{{` and `}}`. |
| The app still uses the old prompt right after moving `prod` | LangSmith caches pulled prompts in memory for about a minute. Tests always load fresh. |
| `Unknown judges` error | `--judges` accepts only `claude`, `deepeval`, or both, comma-separated. |
