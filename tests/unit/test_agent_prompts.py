"""The agent's prompt loader: LangSmith versions, the local fallback, and broken edits.

A fake LangSmith client stands in for the real one, so these need no network or API key.
"""

from datetime import date

import pytest
from langchain_core.load import dumps, loads
from langchain_core.prompts import ChatPromptTemplate

from apps.agent.prompts import (PROMPT_NAME, AgentPrompt, load_prompt, local_prompt, local_template,
                                normalize_ref)

TODAY = date(2026, 12, 1)


class FakeLangSmith:
    """Returns prompts the way Client.pull_prompt does: a template with the commit in its metadata."""

    def __init__(self, text="Support agent. Today is {today}.", commit="1a2b3c4d5e6f", error=None):
        self.text, self.commit, self.error = text, commit, error
        self.calls = []

    def pull_prompt(self, ref, skip_cache=False):
        self.calls.append((ref, skip_cache))
        if self.error:
            raise self.error
        t = ChatPromptTemplate.from_messages([("system", self.text)])
        t.metadata = {"lc_hub_commit_hash": self.commit}
        return t


def test_local_prompt_renders_todays_date():
    prompt = local_prompt()
    text = prompt.render(TODAY)
    assert "Today is 2026-12-01." in text and "{today}" not in text
    assert prompt.source == "local" and prompt.commit is None


@pytest.mark.parametrize("ref, expected", [
    ("staging", f"{PROMPT_NAME}:staging"),
    (f"{PROMPT_NAME}:prod", f"{PROMPT_NAME}:prod"),
    ("local", "local"),
    ("someone/other-prompt:abc", "someone/other-prompt:abc"),
])
def test_tag_shorthand(ref, expected):
    assert normalize_ref(ref) == expected


def test_loads_a_tag_from_langsmith_and_records_the_commit():
    client = FakeLangSmith()
    prompt = load_prompt("staging", client=client, skip_cache=True)
    assert client.calls == [(f"{PROMPT_NAME}:staging", True)]
    assert prompt.source == "langsmith" and prompt.commit == "1a2b3c4d5e6f"
    assert prompt.version == f"{PROMPT_NAME}@1a2b3c4d"
    assert prompt.pinned_ref == f"{PROMPT_NAME}:1a2b3c4d5e6f"     # a later tag move can't change this
    assert prompt.metadata() == {"prompt_ref": f"{PROMPT_NAME}:staging",
                                 "prompt_commit": "1a2b3c4d5e6f", "prompt_source": "langsmith"}
    assert prompt.render(TODAY) == "Support agent. Today is 2026-12-01."


def test_app_falls_back_to_local_copy_when_langsmith_fails():
    prompt = load_prompt("prod", client=FakeLangSmith(error=ConnectionError("offline")))
    assert prompt.source == "local" and prompt.ref == f"{PROMPT_NAME}:prod"
    assert prompt.text() == local_prompt().text()


def test_strict_load_raises_instead_of_testing_another_prompt():
    with pytest.raises(RuntimeError, match="staging"):
        load_prompt("staging", strict=True, client=FakeLangSmith(error=LookupError("tag not found")))


def test_edit_with_unknown_variable_is_caught():
    broken = FakeLangSmith(text="Hello {customer_name}, today is {today}.")
    with pytest.raises(RuntimeError, match="customer_name"):
        load_prompt("staging", strict=True, client=broken)
    assert load_prompt("staging", client=broken).source == "local"   # the app keeps working


def test_escaped_braces_stay_literal():
    prompt = load_prompt("staging", client=FakeLangSmith(text='Reply as JSON like {{"ok": true}}. Today is {today}.'))
    assert prompt.render(TODAY) == 'Reply as JSON like {"ok": true}. Today is 2026-12-01.'


def test_local_copy_survives_the_langsmith_round_trip():
    # push_prompt serializes the template; pull_prompt loads it back. Text and variables must match.
    restored = loads(dumps(local_template()), allowed_objects="core")
    prompt = AgentPrompt(restored, ref="x", commit="c", source="langsmith")
    assert prompt.text() == local_prompt().text()
    assert prompt.template.input_variables == ["today"]


def test_local_ref_never_calls_langsmith():
    client = FakeLangSmith()
    assert load_prompt("local", client=client).source == "local" and client.calls == []
