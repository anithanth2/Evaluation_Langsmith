"""Run an app once per test case and reuse the answer across every test that needs it.

    cache = OutputCache("rag", producer=lambda case: answer(case.question), reuse=False)
    output = cache.get(case)   # calls the app the first time, then returns the saved answer

Answers are saved to results/<name>_outputs.jsonl. With reuse=True (pytest --reuse-outputs),
answers saved by an earlier run are used instead of calling the app again: useful when
you change a judge and want to re-score the same answers.
"""

import json
import threading
import time
from pathlib import Path
from typing import Callable

from eval_utils.config import RESULTS_DIR


class OutputCache:
    def __init__(self, name: str, producer: Callable, reuse: bool = False, results_dir: Path = RESULTS_DIR):
        self.name = name
        self.producer = producer
        self.path = results_dir / f"{name}_outputs.jsonl"
        self._outputs: dict[str, dict] = {}
        self._saved: dict[str, dict] = {}
        self._lock = threading.Lock()   # cases can finish at the same time when run in parallel
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                self._saved = {r["id"]: r for r in map(json.loads, filter(str.strip, f))}
        if reuse:
            self._outputs = dict(self._saved)

    def has(self, case) -> bool:
        return case.id in self._outputs

    def get(self, case) -> dict:
        if case.id not in self._outputs:
            start = time.perf_counter()
            output = dict(self.producer(case))   # the slow part runs outside the lock
            output["id"] = case.id
            output["latency_s"] = round(time.perf_counter() - start, 2)
            with self._lock:
                self._outputs[case.id] = output
                self._save()
        return self._outputs[case.id]

    def _save(self) -> None:
        # Keep earlier answers for cases this run didn't touch (e.g. when running with -k).
        merged = {**self._saved, **self._outputs}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            for record in merged.values():
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
