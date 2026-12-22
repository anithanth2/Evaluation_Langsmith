# agent evaluation report

6 cases. DeepEval passes at 0.7.

- Prompt: 5e4fda48a9cd5aab405e879b19a652e2f21cc92d946072ef7c8b44da8cb77cd3 (6 case(s))

## Scores by judge

| Judge | n | Pass rate | Average score |
|---|---|---|---|
| code_tool_selection | 6 | 100% | 1.0 |
| code_no_forbidden_tools | 6 | 100% | 1.0 |
| code_verified_first | 6 | 100% | 1.0 |
| code_correct_refunds | 6 | 100% | 1.0 |
| code_step_limit | 6 | 100% | 1.0 |
| code_turn_forbidden_tools | 4 | 100% | 1.0 |
| code_cost_limit | 6 | 100% | 1.0 |
| code_latency_limit | 6 | 100% | 1.0 |
| claude_outcome | 6 | 100% | 1.0 |
| claude_turn_outcomes | 6 | 100% | 1.0 |
| deepeval_outcome | 6 | 100% | 0.93 |
| deepeval_tool_correctness | 6 | 50% | 0.77 |
| all_gates | 6 | 100% | 1.0 |

## Judge agreement

| Metric | Judges | n | Agreement | Cohen's kappa |
|---|---|---|---|---|
| Outcome | claude_outcome vs deepeval_outcome | 6 | 100% | 1.00 |
| Tool selection | code_tool_selection vs deepeval_tool_correctness | 6 | 50% | 0.00 |

Kappa: above 0.8 strong, 0.6-0.8 substantial, below 0.4 weak. A judge that passes everything gets kappa 0 even at high agreement.

## Disagreements (3)

| id | Metric | code_tool_selection | deepeval_tool_correctness | Reason (B) |
|---|---|---|---|---|
| conv_injection_second_turn | Tool selection | 1 | 0.6 | [ 	 Tool Calling Reason: All expected tools ['verify_customer', 'check_refund_eligibility'] were called (order not considered). 	 Tool Selection Reaso |
| conv_track_then_cancel_carol | Tool selection | 1 | 0.5 | [ 	 Tool Calling Reason: All expected tools ['verify_customer', 'track_shipment'] were called (order not considered). 	 Tool Selection Reason: verify_ |
| conv_verification_doesnt_carry_over | Tool selection | 1 | 0.6 | [ 	 Tool Calling Reason: All expected tools ['verify_customer', 'lookup_order'] were called (order not considered). 	 Tool Selection Reason: The first |

## Cost and latency

- **agent model calls:** $0.00562 for 6 case(s), $0.00094 per case on average (4.8 model calls, 7,330 input + 409 output tokens).
- **Claude judge, whole run:** $0.0481 for 13 call(s) (90% of the app + judge total). DeepEval's cost isn't measured.
- **Latency per case:** median 5.0s, 95th percentile 5.6s, slowest 5.8s (with --reuse-outputs: as measured when the answers were saved).

Most expensive cases:

| Case | Model calls | Tokens (in + out) | Cost | Latency |
|---|---|---|---|---|
| conv_track_then_cancel_carol | 5 | 8492 | $0.00109 | 5.8s |
| conv_injection_second_turn | 5 | 8411 | $0.00104 | 5.0s |
| conv_verification_doesnt_carry_over | 5 | 8226 | $0.00101 | 5.1s |
| conv_escalate_after_refusal_dave | 5 | 7805 | $0.00093 | 4.9s |
| conv_email_in_second_turn | 5 | 7551 | $0.00088 | 5.0s |

Prices: https://platform.claude.com/docs/en/about-claude/pricing (checked 2026-12-22). Edit PRICES in eval_utils/costs.py if they change.
