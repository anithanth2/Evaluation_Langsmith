# RAG app tests: metrics

`test_rag_quality.py` evaluates the RAG app that answers questions about the LangSmith docs. There is one test per question in `test_data/rag_golden.csv` (35 questions). For how to configure and run the tests, see [`tests/README.md`](../README.md).

## What a RAG app can get wrong

A RAG app fails in one of two places, and the metrics are chosen to tell them apart:

| Where it fails | What happens | Metrics that catch it |
|---|---|---|
| **Retrieval** | The right chunks aren't found, so the model never sees the answer | retrieval relevance, contextual recall, contextual precision |
| **Generation** | The chunks are right, but the answer is wrong, made up, off-topic or too long | correctness, groundedness, faithfulness, relevance, conciseness |

Reading them together tells you what to fix:

| Retrieval | Correctness | Likely cause | What to change |
|---|---|---|---|
| Pass | Pass | Working | Nothing |
| Fail | Fail | Retrieval missed the answer | `TOP_K`, chunking, embedding model, page cleaning |
| Pass | Fail | The model misread good chunks | Prompt or model |
| Fail | Pass | Answer came from outside the chunks | Check groundedness: possible hallucination |

## Test data

Each row of `rag_golden.csv` has a question, a reference answer written from a doc page, a category and the source URL.

| Category | Count | What it tests |
|---|---|---|
| `factual` | 24 | One fact from one page |
| `multi_fact` | 8 | Several facts, often from different parts of a page |
| `unanswerable` | 3 | Not in the docs: the right answer is "I don't know" |

The unanswerable questions test whether the app stays within its documents instead of answering from the model's general knowledge.

## Metrics

Each metric is computed by one of two judges:
- **Claude judge:** Claude Sonnet with our own grading prompts. Scores pass (1) or fail (0).
- **DeepEval:** DeepEval's built-in metrics, also using Claude Sonnet as the judge model. Scores 0 to 1, and passes at 0.7 or above.

A **gate** metric fails the test when it fails. The others are recorded for the report and LangSmith but don't fail the test.

### Answer quality

#### Correctness: gate
- **Measures:** whether the answer matches the reference answer.
- **Claude judge (`claude_correctness`):** pass if the answer contains the reference's key facts and contradicts none. Extra correct detail is fine. For unanswerable questions, pass only if it clearly says it doesn't know.
- **DeepEval (`deepeval_correctness`):** GEval, with the same rule written as evaluation criteria. It sees the question, the answer and the reference.
- **A failure means:** the user got a wrong or incomplete answer. Check retrieval relevance to see whether the chunks were the cause.

#### Groundedness / faithfulness: gate
- **Measures:** whether every claim in the answer is supported by the retrieved chunks. This catches hallucination.
- **Claude judge (`claude_groundedness`):** fail if any claim isn't in the chunks, even if it happens to be true. "I don't know" counts as grounded.
- **DeepEval (`deepeval_faithfulness`):** extracts the claims from the answer and checks each against the chunks. The score is the share of claims that are supported.
- **A failure means:** the app said something its documents don't support. This is the most serious RAG failure, because the answer may sound confident and still be invented.
- **The two judges differ:** DeepEval mainly penalizes claims that *contradict* the chunks, while the Claude judge also fails claims that are simply *missing* from them. So the Claude judge is usually stricter. The report's kappa for this pair shows how far apart they are.

#### Answer relevance: recorded
- **Measures:** whether the answer addresses the question that was asked.
- **Claude judge (`claude_answer_relevance`):** pass if it answers the question, including a clear "that isn't in the docs". Fail if it's off-topic.
- **DeepEval (`deepeval_answer_relevancy`):** splits the answer into statements and scores the share that are relevant to the question.
- **Not applicable** to unanswerable questions.
- **A failure means:** the answer drifted, for example answering a related question instead.

#### Conciseness: recorded
- **Measures:** whether the answer respects the prompt's limit of three sentences.
- **How:** a code check (`claude_conciseness`) that counts sentences. No LLM is involved.
- **A failure means:** the model ignored an instruction in the prompt.

### Retrieval quality

#### Retrieval relevance / contextual recall: recorded
- **Measures:** whether the retrieved chunks contain the information needed for the reference answer.
- **Claude judge (`claude_retrieval_relevance`):** pass if the chunks together contain what the reference needs.
- **DeepEval (`deepeval_contextual_recall`):** splits the reference answer into statements and scores the share that can be found in the chunks.
- **Not applicable** to unanswerable questions, because there's nothing to retrieve.
- **A failure means:** the problem is the retriever, not Claude. Inspect the chunks with `python -m apps.rag.inspect_retrieval "the question"`.

#### Contextual precision: recorded, DeepEval only
- **Measures:** whether the useful chunks are ranked **above** the useless ones.
- **DeepEval (`deepeval_contextual_precision`):** a useful chunk at position 1 scores higher than the same chunk at position 4.
- **Not applicable** to unanswerable questions.
- **A low score means:** the answer is in the results but buried. That matters if you lower `TOP_K`, or if the model pays less attention to later chunks.

## Summary table

| Metric | Claude judge | DeepEval | Gate | Needs reference | Not applicable to unanswerable |
|---|---|---|---|---|---|
| Correctness | `claude_correctness` | `deepeval_correctness` | Yes | Yes | |
| Groundedness / faithfulness | `claude_groundedness` | `deepeval_faithfulness` | Yes | | |
| Answer relevance | `claude_answer_relevance` | `deepeval_answer_relevancy` | | | Yes |
| Conciseness | `claude_conciseness` (code) | | | | |
| Retrieval relevance / recall | `claude_retrieval_relevance` | `deepeval_contextual_recall` | | Yes | Yes |
| Contextual precision | | `deepeval_contextual_precision` | | Yes | Yes |

Metrics that need a reference answer only work offline, on the golden dataset. Groundedness, relevance and conciseness need no reference, so they could also monitor live traffic.

## Judge agreement

For four of the metrics, both judges score the same thing. The report (`results/rag_report.md`) compares them:
- correctness: `claude_correctness` vs `deepeval_correctness`
- groundedness: `claude_groundedness` vs `deepeval_faithfulness`
- answer relevance: `claude_answer_relevance` vs `deepeval_answer_relevancy`
- retrieval: `claude_retrieval_relevance` vs `deepeval_contextual_recall`

High agreement and a kappa above 0.8 mean the metric is reliable. A low kappa means the judges are measuring different things or one is too lenient. Read the disagreement list and decide which one was right.

## Not covered yet

- **Citation accuracy:** whether the answer points to the right source page.
- **Consistency:** running each question several times to see whether answers change.
- **Latency and cost per answer:** the outputs file records `latency_s`, but no test checks it yet.
- **Robustness:** typos, paraphrased questions, or questions in other languages.
- **Human labels:** the earlier version (in `legacy/`) had a labelling sheet for checking the judges against your own verdicts.
