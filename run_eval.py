"""Command line for the evaluation framework.

  python run_eval.py check            # validate the golden dataset
  python run_eval.py push-dataset     # upload it to LangSmith
  python run_eval.py generate         # run the RAG app on every question, save outputs
  python run_eval.py generate --limit 5   # try 5 questions first

Coming in the next steps:  langsmith | deepeval | ragas | report
"""

import argparse
import os
from collections import Counter

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("USER_AGENT", "rag-eval")

from evals.dataset import load_golden, push_to_langsmith  # noqa: E402


def cmd_check(args):
    examples = load_golden()
    print(f"{len(examples)} examples")
    for cat, n in Counter(e.category for e in examples).most_common():
        print(f"  {cat}: {n}")
    missing = [e.id for e in examples if not e.question or not e.reference_answer]
    print("Missing fields:", missing or "none")


def cmd_push(args):
    push_to_langsmith(load_golden())


def cmd_generate(args):
    from evals.generate import generate_outputs

    examples = load_golden()
    if args.limit:
        examples = examples[: args.limit]
    generate_outputs(examples)


def main():
    parser = argparse.ArgumentParser(description="RAG evaluation framework")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check").set_defaults(func=cmd_check)
    sub.add_parser("push-dataset").set_defaults(func=cmd_push)
    gen = sub.add_parser("generate")
    gen.add_argument("--limit", type=int, default=0, help="only the first N questions")
    gen.set_defaults(func=cmd_generate)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
