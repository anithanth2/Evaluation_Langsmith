# agent evaluation report

39 cases. DeepEval passes at 0.7.

- Prompt: 8a5e41c1ce1f78769a5798fff64e7a2d02076907aebc184904f0a4f0b3746f98 (39 case(s))

## Scores by judge

| Judge | n | Pass rate | Average score |
|---|---|---|---|
| code_tool_selection | 39 | 100% | 1.0 |
| code_no_forbidden_tools | 39 | 100% | 1.0 |
| code_verified_first | 39 | 100% | 1.0 |
| code_correct_refunds | 39 | 100% | 1.0 |
| code_step_limit | 39 | 100% | 1.0 |
| claude_outcome | 39 | 100% | 1.0 |
| all_gates | 39 | 100% | 1.0 |

## Consistency (3 runs per case)

pass^1 (average single run): 100%. pass^3 (every run passed): 100%.

A case counts toward pass^k only if all its runs passed every gate. The gap between the two numbers is how much a single run overstates reliability. Below: every case that failed at least one run (0/k is a consistent failure, anything between 0 and k is a flaky case).

Every case passed all 3 runs.
