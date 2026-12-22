"""Token usage, cost and the price table.

Apps save the token counts of every model call in their output (output["usage"]); the cost is
worked out from those counts when a report is written, using PRICES below. So when prices change,
edit PRICES and re-run with --reuse-outputs: costs are recalculated without calling the apps.

    usage = usage_record("anthropic:claude-haiku-5-5", calls_from_langchain(messages))
    cost_of(usage)          # dollars, or None if the model isn't in PRICES
    JUDGE_USAGE.totals()    # what the Claude judge has cost so far in this run
"""

import threading
from dataclasses import dataclass

PRICES_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing (checked 2026-12-22)"


@dataclass(frozen=True)
class Rates:
    """Dollars per million tokens."""
    input: float
    output: float
    cache_write: float   # 5-minute cache writes
    cache_read: float    # cache hits and refreshes


# model id -> [(largest prompt size this tier covers, rates)]; None = no upper limit.
# Haiku 5.5 charges more for prompts over 100,000 tokens.
PRICES: dict[str, list[tuple[int | None, Rates]]] = {
    "claude-haiku-5-5": [(100_000, Rates(input=0.10, output=0.50, cache_write=0.125, cache_read=0.01)),
                         (None, Rates(input=0.50, output=2.50, cache_write=0.625, cache_read=0.05))],
    "claude-sonnet-5-5": [(None, Rates(input=2.00, output=10.00, cache_write=2.50, cache_read=0.10))],
}


def model_id(name) -> str:
    """'anthropic:claude-haiku-5-5' -> 'claude-haiku-5-5'. Also accepts a chat model object
    (its .model, or its class name if it has none); an unknown model simply has no price."""
    if not isinstance(name, str):
        name = getattr(name, "model", None) or getattr(name, "model_name", None) or type(name).__name__
    return str(name).split(":", 1)[-1]


def _call(input_tokens=0, output_tokens=0, cache_read=0, cache_write=0) -> dict:
    """One model call. input is the UNcached input; cached tokens are counted separately."""
    return {"input": int(input_tokens or 0), "output": int(output_tokens or 0),
            "cache_read": int(cache_read or 0), "cache_write": int(cache_write or 0)}


def calls_from_langchain(messages) -> list[dict]:
    """Token counts of every model reply in a LangChain message list (one per agent step).
    LangChain's input_tokens include cached tokens, so those are taken out of `input`."""
    calls = []
    for m in messages:
        usage = getattr(m, "usage_metadata", None)
        if not usage:
            continue
        details = usage.get("input_token_details") or {}
        cache_read = details.get("cache_read") or 0
        cache_write = details.get("cache_creation") or 0
        calls.append(_call(usage.get("input_tokens", 0) - cache_read - cache_write,
                           usage.get("output_tokens", 0), cache_read, cache_write))
    return calls


def call_from_anthropic(response) -> dict:
    """Token counts of one Anthropic SDK response (its input_tokens already exclude the cache)."""
    u = getattr(response, "usage", None)
    if u is None:
        return _call()
    return _call(getattr(u, "input_tokens", 0), getattr(u, "output_tokens", 0),
                 getattr(u, "cache_read_input_tokens", 0), getattr(u, "cache_creation_input_tokens", 0))


def usage_record(model: str, calls: list[dict]) -> dict:
    """What an app saves in its output: the model and every call's token counts."""
    return {
        "model": model_id(model),
        "calls": calls,
        "model_calls": len(calls),
        "input_tokens": sum(c["input"] + c["cache_read"] + c["cache_write"] for c in calls),
        "output_tokens": sum(c["output"] for c in calls),
    }


def call_cost(model: str, call: dict) -> float | None:
    tiers = PRICES.get(model_id(model))
    if not tiers:
        return None
    prompt = call["input"] + call["cache_read"] + call["cache_write"]
    rates = next(r for limit, r in tiers if limit is None or prompt <= limit)
    return (call["input"] * rates.input + call["output"] * rates.output
            + call["cache_read"] * rates.cache_read + call["cache_write"] * rates.cache_write) / 1_000_000


def cost_of(usage: dict | None) -> float | None:
    """Dollars for a saved usage record. None if there is none (older outputs) or the model has no price."""
    if not usage or not usage.get("calls"):
        return None
    costs = [call_cost(usage["model"], c) for c in usage["calls"]]
    return None if any(c is None for c in costs) else sum(costs)


class UsageMeter:
    """Adds up model calls made from several threads, e.g. every Claude judge call in a run."""

    def __init__(self):
        self._lock = threading.Lock()
        self._calls: list[tuple[str, dict]] = []

    def add(self, model: str, call: dict) -> None:
        with self._lock:
            self._calls.append((model_id(model), call))

    def totals(self) -> dict:
        with self._lock:
            calls = list(self._calls)
        costs = [call_cost(m, c) for m, c in calls]
        return {"calls": len(calls),
                "input_tokens": sum(c["input"] + c["cache_read"] + c["cache_write"] for _, c in calls),
                "output_tokens": sum(c["output"] for _, c in calls),
                "cost_usd": None if any(c is None for c in costs) else sum(costs)}


JUDGE_USAGE = UsageMeter()   # every Claude judge call in this process (both apps, calibration too)
