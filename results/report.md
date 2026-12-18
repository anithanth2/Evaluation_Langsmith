# RAG evaluation report: LangSmith vs DeepEval

35 questions. DeepEval scores count as a pass at 0.7 or above.

## How often the two judges agree

| Metric | n | LangSmith pass rate | DeepEval pass rate | Agreement | Cohen's kappa |
|---|---|---|---|---|---|
| Correctness | 35 | 69% | 66% | 97% | 0.94 |
| Groundedness / faithfulness | 35 | 89% | 100% | 89% | 0.00 |
| Answer relevance | 32 | 84% | 100% | 84% | 0.00 |
| Retrieval (recall) | 32 | 62% | 66% | 97% | 0.93 |

## Where they disagree (11)

| id | Metric | LangSmith | DeepEval | DeepEval reason |
|---|---|---|---|---|
| q10 | Correctness | pass | 0.60 | The Expected Output does not say the information is unavailable, so the Actual Output must contain every key fact and contradict none. It covers most of them. I |
| q07 | Groundedness / faithfulness | fail | 1.00 | The score is 1.00 because there are no contradictions between the actual output and the retrieval context. Every claim is fully supported by the provided inform |
| q19 | Groundedness / faithfulness | fail | 1.00 | The score is 1.00 because there are no contradictions between the actual output and the retrieval context. Everything in the output is faithful to the source ma |
| q26 | Groundedness / faithfulness | fail | 1.00 | The score is 1.00 because there are no contradictions between the actual output and the retrieval context. Every claim is fully supported by the provided inform |
| q35 | Groundedness / faithfulness | fail | 1.00 | The score is 1.00 because there are no contradictions between the actual output and the retrieval context. Everything stated is fully supported by the provided  |
| q02 | Answer relevance | fail | 0.75 | The score is 0.75 because most of the response addresses how to send traces to a specific LangSmith project, but it also includes a statement about listing runs |
| q03 | Answer relevance | fail | 1.00 | The score is 1.00 because the response stayed fully focused on what happens when LANGSMITH_PROJECT is not set, with no irrelevant statements. Great job staying  |
| q20 | Answer relevance | fail | 1.00 | The score is 1.00 because the response stayed fully on topic, with no irrelevant statements, and addressed which formats a LangSmith dataset can be exported to. |
| q25 | Answer relevance | fail | 1.00 | The score is 1.00 because the response stayed fully on topic and directly addressed how to create a pairwise annotation queue, with no irrelevant statements. Gr |
| q29 | Answer relevance | fail | 1.00 | The score is 1.00 because the response stayed fully on topic and addressed what each workspace role can do on the Enterprise plan, with no irrelevant statements |
| q10 | Retrieval (recall) | fail | 1.00 | The score is 1.00 because the single sentence in the expected output is fully supported by the nodes in retrieval context. The 1st node describes the experiment |

Read the LangSmith judge's reasoning for these in the experiment, then decide who was right.

## Judges vs your labels

No human labels yet. Run:  python run_eval.py label-template
