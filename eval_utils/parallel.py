"""Run a slow function for many test cases at once, with a fixed number of workers.

    results = run_parallel(cases, work, workers=4, on_done=print_progress)
    results["refund_allowed_alice"]   # the function's return value, or the exception it raised

Threads are used because the work is waiting on API calls, not computing. Each task runs
in a fresh copy of the caller's context, so per-run state kept in context variables
(like the agent's database session) never leaks between cases.
"""

import contextvars
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable


def run_parallel(cases, work: Callable, workers: int = 1,
                 on_done: Callable[[str, int, int, BaseException | None], None] | None = None) -> dict:
    """Call work(case) for every case. Returns {case.id: result or the exception raised}.

    Exceptions are returned, not raised, so one failing case doesn't stop the others;
    the test for that case re-raises it (and a pytest.skip inside work becomes a skip).
    """
    cases = list(cases)
    results: dict = {}
    if not cases:
        return results

    def run_one(case):
        try:
            return contextvars.copy_context().run(work, case), None
        except BaseException as exc:  # includes pytest's skip/fail outcomes
            return None, exc

    with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="eval") as pool:
        futures = {pool.submit(run_one, case): case for case in cases}
        for done, future in enumerate(as_completed(futures), start=1):
            case = futures[future]
            value, error = future.result()
            results[case.id] = error if error is not None else value
            if on_done:
                on_done(case.id, done, len(cases), error)
    return results
