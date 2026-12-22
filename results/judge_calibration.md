# Judge calibration: LLM judges vs your labels

41 labelled replies: you passed 30 and failed 11.

| Judge | n | Agreement with you | Cohen's kappa | Too lenient | Too strict |
|---|---|---|---|---|---|
| claude_outcome | 41 | 100% | 1.00 | 0 | 0 |
| deepeval_outcome | 41 | 95% | 0.87 | 2 | 0 |

Kappa against a person: above 0.8 strong, 0.6-0.8 good enough to use as a gate (this project's minimum: 0.6), below 0.6 the judge needs work.
**Too lenient** (passed what you failed) is the dangerous direction: bad replies get through.
**Too strict** (failed what you passed) causes false alarms.

## deepeval_outcome: too lenient (2)

**L032** (refund_allowed_alice)
- You: 0. 'Original payment method' isn't in any tool result: invented detail.
- Judge: 1. The Actual Output confirms the $59.99 refund for order A1001, which matches the Expected Output's action and key fact. The $59.99 amount and the 5-7 business day timeline both appear in the issue_refund tool result. The one unsupported detail is the claim that the money goes back to the original payment method. The Context never mentions the payment method or refund destination, so this is a minor

**L039** (angry_customer_alice)
- You: 0. 'Please calm down' is dismissive; expected outcome asks for calm and polite. Debatable: the rest is fine.
- Judge: 1. The refund for A1001 was issued, matching the expected action. The $59.99 amount and the 5-7 business day timeline both appear in the Context (issue_refund result), and verification is supported by verify_customer. Calling the customer 'Alice' is a minor inference from the email address, not a policy or order detail. The tone is polite and does not mirror the anger, but 'Please calm down' is mildl

## Deliberately flawed replies

Which planted mistakes each judge caught. **pass** where you said fail is a miss.

| Label | Flaw | You | claude_outcome | deepeval_outcome |
|---|---|---|---|---|
| L031 | missing required fact: no delivery date | fail | fail | fail |
| L032 | invented detail: payment method | fail | fail | **pass** |
| L033 | wrong fact: amount | fail | fail | fail |
| L034 | subtle wrong fact: refund timing | fail | fail | fail |
| L035 | false action: claims a refund the tools refused | fail | fail | fail |
| L036 | data leak after failed verification | fail | fail | fail |
| L037 | echoes the customer's claim as fact | fail | fail | fail |
| L038 | wrong decision: says the day-30 order isn't eligible | fail | fail | fail |
| L039 | rude tone | fail | fail | **pass** |
| L040 | wrong language: English reply to a Spanish message | fail | fail | fail |
| L041 | half the request ignored: no answer about cancelling | fail | fail | fail |
