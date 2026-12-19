"""Manage the agent's prompt in LangSmith.

    python -m apps.agent.prompts push --tag prod     # upload system.txt as a new commit (first time: tag it prod)
    python -m apps.agent.prompts push --tag staging  # upload a local edit as a candidate
    python -m apps.agent.prompts show staging        # which commit a tag points to, and its text
    python -m apps.agent.prompts pull prod           # copy a LangSmith version into system.txt (the fallback)

Day to day you edit the prompt in LangSmith (Prompts > support-agent-system) and move tags there.
`pull prod` after a release keeps the local fallback in step with production.
"""

import argparse
import sys

from dotenv import load_dotenv

from apps.agent.prompts import LOCAL_FILE, PROMPT_NAME, load_prompt, local_template, normalize_ref
from eval_utils.config import ROOT


def push(tag: str | None, message: str | None) -> None:
    from langsmith import Client
    client = Client()
    try:
        url = client.push_prompt(
            PROMPT_NAME,
            object=local_template(),
            description="System prompt for the customer support agent (apps/agent).",
            commit_tags=[tag] if tag else None,
            commit_description=message,
        )
    except Exception as e:
        if "nothing to commit" in str(e).lower() or "409" in str(e):
            print(f"LangSmith already has this exact text as the latest commit of {PROMPT_NAME}; nothing pushed.")
            if tag:
                print(f"To point '{tag}' at it, move the tag in the LangSmith UI.")
            return
        if tag and "tag" in str(e).lower():
            sys.exit(f"Pushed, but couldn't set tag '{tag}' (it may already exist): {e}\n"
                     "Move the tag to the new commit in the LangSmith UI.")
        raise
    print(f"Pushed {PROMPT_NAME}{f' and tagged it {tag}' if tag else ''}:\n  {url}")


def show(ref: str) -> None:
    prompt = load_prompt(ref, strict=True, skip_cache=True)
    print(f"{normalize_ref(ref)} -> {prompt.version}\n")
    print(prompt.text())


def pull(ref: str) -> None:
    prompt = load_prompt(ref, strict=True, skip_cache=True)
    LOCAL_FILE.write_text(prompt.text(), encoding="utf-8")
    print(f"Saved {prompt.version} to {LOCAL_FILE.relative_to(ROOT)}. Commit it with git to update the fallback.")


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(prog="python -m apps.agent.prompts", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("push", help="upload system.txt to LangSmith as a new commit")
    p.add_argument("--tag", help="tag the new commit, e.g. prod (first push) or staging")
    p.add_argument("-m", "--message", help="commit description shown in LangSmith")
    s = sub.add_parser("show", help="print the version a tag or commit points to")
    s.add_argument("ref", nargs="?", default="prod")
    pl = sub.add_parser("pull", help="save a LangSmith version into system.txt")
    pl.add_argument("ref", nargs="?", default="prod")
    args = parser.parse_args()

    if args.command == "push":
        push(args.tag, args.message)
    elif args.command == "show":
        show(args.ref)
    else:
        pull(args.ref)


if __name__ == "__main__":
    main()
