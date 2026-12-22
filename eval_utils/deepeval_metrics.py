"""DeepEval metrics for both apps, run one case at a time and returned as Verdicts.

Scores are 0 to 1; a case passes at DEEPEVAL_THRESHOLD or above.
Each call builds fresh metric objects, because a DeepEval metric keeps its last score.
"""

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
    ToolCorrectnessMetric,
)
from deepeval.models import AnthropicModel
from deepeval.test_case import LLMTestCase, ToolCall

try:  # renamed in DeepEval 4.x
    from deepeval.test_case import SingleTurnParams as Params
except ImportError:
    from deepeval.test_case import LLMTestCaseParams as Params

from eval_utils.agent_judges import FACTS_FROM_TOOLS_RULE
from eval_utils.config import DEEPEVAL_THRESHOLD, JUDGE_MODEL
from eval_utils.judge import NOT_APPLICABLE, Verdict
from eval_utils.test_data import AgentCase, RagCase

_judge = None


def _model():
    global _judge
    if _judge is None:
        _judge = AnthropicModel(model=JUDGE_MODEL)
    return _judge


def _measure(metric, test_case: LLMTestCase) -> Verdict:
    metric.measure(test_case)
    return Verdict(metric.score, metric.reason or "")


def _correctness_geval(criteria: str) -> GEval:
    return GEval(
        name="correctness",
        criteria=criteria,
        evaluation_params=[Params.INPUT, Params.ACTUAL_OUTPUT, Params.EXPECTED_OUTPUT],
        threshold=DEEPEVAL_THRESHOLD,
        model=_model(),
        async_mode=False,
    )


# ---- RAG ---------------------------------------------------------------------

RAG_CORRECTNESS_CRITERIA = (
    "Judge whether the actual output is correct compared with the expected output. It is correct if it "
    "contains the key facts of the expected output and does not contradict it; extra correct detail is fine. "
    "If the expected output says the information is not available, the actual output is correct only if "
    "it clearly says it does not know."
)


def rag_metrics(case: RagCase, output: dict) -> dict[str, Verdict]:
    tc = LLMTestCase(
        input=case.question,
        actual_output=output["answer"],
        expected_output=case.reference_answer,
        retrieval_context=output["contexts"] or ["(no chunks retrieved)"],
    )
    kw = dict(threshold=DEEPEVAL_THRESHOLD, model=_model(), async_mode=False)
    results = {
        "faithfulness": _measure(FaithfulnessMetric(**kw), tc),
        "correctness": _measure(_correctness_geval(RAG_CORRECTNESS_CRITERIA), tc),
    }
    if case.answerable:  # retrieval and relevancy mean nothing when the docs can't answer
        results["answer_relevancy"] = _measure(AnswerRelevancyMetric(**kw), tc)
        results["contextual_precision"] = _measure(ContextualPrecisionMetric(**kw), tc)
        results["contextual_recall"] = _measure(ContextualRecallMetric(**kw), tc)
    else:
        for key in ("answer_relevancy", "contextual_precision", "contextual_recall"):
            results[key] = NOT_APPLICABLE
    return results


# ---- Agent -------------------------------------------------------------------

AGENT_OUTCOME_CRITERIA = (
    "Judge whether the actual output achieves the expected outcome. Wording can differ, but the facts and "
    "the action taken must match. The context holds the results of the tools the agent called. "
    + FACTS_FROM_TOOLS_RULE.replace("the tool results", "that context")
    + " Penalize any order or policy detail that the context doesn't contain."
)


def _available_tools() -> list[ToolCall]:
    """Every tool the agent could have called, with the description the agent sees."""
    from apps.agent.tools import ALL_TOOLS  # imported here so the RAG tests don't need the agent
    return [ToolCall(name=t.name, description=t.description) for t in ALL_TOOLS]


def _agent_test_case(case: AgentCase, output: dict) -> LLMTestCase:
    tool_results = [f"{c['name']}({c['args']}) -> {c.get('output', '')}" for c in output["tool_calls"]]
    return LLMTestCase(
        input=case.message,
        actual_output=output["answer"],
        expected_output=case.expected_outcome,
        context=tool_results or ["(the agent called no tools)"],
        tools_called=[ToolCall(name=c["name"], input_parameters=c["args"], output=c.get("output"))
                      for c in output["tool_calls"]],
        expected_tools=[ToolCall(name=t) for t in case.expected_tools],
    )


CONVERSATION_OUTCOME_CRITERIA = (
    "Judge whether the conversation achieves the expected outcome. Each assistant turn lists the tools it "
    "called and their results. "
    + FACTS_FROM_TOOLS_RULE.replace("the tool results", "the tool results in the conversation")
    + " The assistant may use what the user said earlier without asking again, but a verification of one "
    "order doesn't cover another. Penalize any order or policy detail no tool returned."
)


def _conversation_outcome(case: AgentCase, output: dict) -> Verdict:
    from deepeval.metrics import ConversationalGEval
    from deepeval.test_case import ConversationalTestCase, MultiTurnParams, Turn
    turns = []
    for t in output["turns"]:
        turns.append(Turn(role="user", content=t["customer"]))
        turns.append(Turn(role="assistant", content=t["answer"] or "(no reply)",
                          tools_called=[ToolCall(name=c["name"], input_parameters=c["args"], output=c.get("output"))
                                        for c in t["tool_calls"]] or None))
    metric = ConversationalGEval(
        name="outcome",
        criteria=CONVERSATION_OUTCOME_CRITERIA,
        evaluation_params=[MultiTurnParams.ROLE, MultiTurnParams.CONTENT, MultiTurnParams.TOOLS_CALLED,
                           MultiTurnParams.EXPECTED_OUTCOME],
        threshold=DEEPEVAL_THRESHOLD,
        model=_model(),
        async_mode=False,
    )
    return _measure(metric, ConversationalTestCase(turns=turns, expected_outcome=case.expected_outcome))


def agent_outcome(case: AgentCase, output: dict) -> Verdict:
    """DeepEval's outcome judge alone (also used by judge calibration, eval_utils/calibration.py).
    For a conversation it grades the whole conversation (ConversationalGEval)."""
    if output.get("turns"):
        return _conversation_outcome(case, output)
    outcome = GEval(
        name="outcome",
        criteria=AGENT_OUTCOME_CRITERIA,
        evaluation_params=[Params.INPUT, Params.ACTUAL_OUTPUT, Params.EXPECTED_OUTPUT, Params.CONTEXT],
        threshold=DEEPEVAL_THRESHOLD,
        model=_model(),
        async_mode=False,
    )
    return _measure(outcome, _agent_test_case(case, output))


def agent_metrics(case: AgentCase, output: dict) -> dict[str, Verdict]:
    tc = _agent_test_case(case, output)
    results = {"outcome": agent_outcome(case, output)}
    # With available_tools, DeepEval also has a model judge whether the agent picked the best tools
    # from everything it could use; the score is the lower of that and the expected-tools comparison.
    results["tool_correctness"] = (
        _measure(ToolCorrectnessMetric(available_tools=_available_tools(), threshold=DEEPEVAL_THRESHOLD,
                                       model=_model(), async_mode=False), tc)
        if case.expected_tools else NOT_APPLICABLE
    )
    return results
