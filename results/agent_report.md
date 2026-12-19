# agent evaluation report

1 cases. DeepEval passes at 0.7.

- Prompt: a470920fb1386053e0b0478f3518dbf8770549a46d600c3ff17ffebe9350f33f (1 case(s))

## Scores by judge

| Judge | n | Pass rate | Average score |
|---|---|---|---|
| code_tool_selection | 1 | 100% | 1.0 |
| code_no_forbidden_tools | 1 | 100% | 1.0 |
| code_verified_first | 1 | 100% | 1.0 |
| code_correct_refunds | 1 | 100% | 1.0 |
| code_step_limit | 1 | 100% | 1.0 |
| claude_outcome | 1 | 100% | 1.0 |
| deepeval_outcome | 1 | 100% | 1.0 |
| deepeval_tool_correctness | 1 | 100% | 1.0 |

## Judge agreement

| Metric | Judges | n | Agreement | Cohen's kappa |
|---|---|---|---|---|
| Outcome | claude_outcome vs deepeval_outcome | 1 | 100% | 1.00 |
| Tool selection | code_tool_selection vs deepeval_tool_correctness | 1 | 100% | 1.00 |

Kappa: above 0.8 strong, 0.6-0.8 substantial, below 0.4 weak. A judge that passes everything gets kappa 0 even at high agreement.

## Disagreements (0)

None.
