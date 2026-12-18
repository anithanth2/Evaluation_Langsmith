"""Command line for the evaluation framework.

  python run_eval.py check            # validate the golden dataset
  python run_eval.py push-dataset     # upload it to LangSmith
  python run_eval.py generate         # run the RAG app on every question, save outputs
  python run_eval.py generate --limit 5   # try 5 questions first
  python run_eval.py langsmith --limit 3  # score 3 saved outputs (cheap trial)
  python run_eval.py langsmith            # score all, as experiment "rag-v1-..."
  python run_eval.py deepeval --limit 3   # DeepEval on 3 saved outputs (cheap trial)
  python run_eval.py deepeval             # DeepEval on all
  python run_eval.py label-template       # questions for you to label by hand
  python run_eval.py report               # LangSmith vs DeepEval vs your labels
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


def cmd_langsmith(args):
    from evals.langsmith_eval import run_langsmith_eval

    run_langsmith_eval(experiment_prefix=args.prefix, limit=args.limit)


def cmd_deepeval(args):
    from evals.deepeval_eval import run_deepeval

    run_deepeval(limit=args.limit)


def cmd_label_template(args):
    from evals.report import make_label_template

    make_label_template(n=args.n)


def cmd_report(args):
    from evals.report import build_report

    build_report()


def main():
    parser = argparse.ArgumentParser(description="RAG evaluation framework")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check").set_defaults(func=cmd_check)
    sub.add_parser("push-dataset").set_defaults(func=cmd_push)
    gen = sub.add_parser("generate")
    gen.add_argument("--limit", type=int, default=0, help="only the first N questions")
    gen.set_defaults(func=cmd_generate)
    ls = sub.add_parser("langsmith", help="score saved outputs with LangSmith evaluators")
    ls.add_argument("--prefix", default="rag-v1", help="experiment name prefix in LangSmith")
    ls.add_argument("--limit", type=int, default=0, help="only the first N examples")
    ls.set_defaults(func=cmd_langsmith)
    de = sub.add_parser("deepeval", help="score saved outputs with DeepEval metrics")
    de.add_argument("--limit", type=int, default=0, help="only the first N outputs")
    de.set_defaults(func=cmd_deepeval)
    lt = sub.add_parser("label-template", help="create data/human_labels.csv to label by hand")
    lt.add_argument("--n", type=int, default=20, help="number of questions to label")
    lt.set_defaults(func=cmd_label_template)
    sub.add_parser("report", help="compare LangSmith, DeepEval and your labels").set_defaults(func=cmd_report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
