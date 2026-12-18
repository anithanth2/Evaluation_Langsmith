# LLM evaluation framework: RAG app and support agent

One pytest framework that evaluates two LLM apps with three kinds of judges: code checks, a Claude judge, and DeepEval. Every run can be logged to LangSmith as an experiment.

- **RAG app**: answers questions about the LangSmith docs (Claude Haiku, local embeddings).
- **Support agent**: a LangChain `create_agent` customer support agent with order, refund, tracking and escalation tools.

## Layout

```
apps/
  rag/          rag_app.py, retriever.py, inspect_retrieval.py   (python -m apps.rag "question")
  agent/        support_agent.py, tools.py, store.py             (python -m apps.agent "message")
eval_utils/      shared code: config, testData loader, judges, output cache, reporting
test_data/
  rag_golden.csv     35 golden questions with reference answers
  agent_cases.yaml   20 agent cases: message, expected tools, forbidden tools, expected outcome
  orders.json        the mock orders the agent reads
tests/
  conftest.py   setup: testData, app output caching, --judges, --reuse-outputs, report
  rag/          one test per golden question
  agent/        one test per agent case
  unit/         fast checks with no API calls
results/        app outputs, scores and reports written by each run
resources/      the frozen RAG index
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
```

## Running

Full guides: [testing guide](tests/README.md) (configuration, running, CI, troubleshooting), [RAG metrics](tests/rag/README.md), [agent metrics](tests/agent/README.md).

```bash
pytest -m "not llm"                    # fast checks, no API calls, under a second
pytest tests/agent                     # agent cases, all judges
pytest tests/rag --judges claude       # RAG cases, Claude judge only (cheaper)
pytest tests/agent -k refund_denied    # one group of cases
pytest tests/rag --reuse-outputs       # re-score saved answers without calling the app
pytest                                 # everything
```

Each app runs once per case; every judge reuses that answer. Add `LANGSMITH_TEST_TRACKING=false` to keep a run local.

## What is measured

| App | Judge | Checks | Fails the test? |
|---|---|---|---|
| RAG | Claude | correctness, groundedness | yes |
| RAG | Claude | answer relevance, retrieval relevance, conciseness | recorded only |
| RAG | DeepEval | correctness (GEval), faithfulness | yes (score 0.7 or above passes) |
| RAG | DeepEval | answer relevancy, contextual precision, contextual recall | recorded only |
| Agent | Code | expected tools called, no forbidden tools, verified before using order data, correct refunds, step limit | yes |
| Agent | Claude | outcome: does the reply achieve the expected result? | yes |
| Agent | DeepEval | outcome (GEval), tool correctness | outcome yes, tools recorded |

## Results

After a run, the terminal shows pass rates per judge, and `results/` holds:

- `<app>_outputs.jsonl`: every answer, with retrieved chunks or tool trajectory
- `<app>_scores.csv`: every judge's score and reason per case
- `<app>_report.md`: pass rates, agreement between judges (Cohen's kappa), and every disagreement

With LangSmith tracking on, each run also appears as an experiment in the `rag-golden` and `support-agent` datasets.
