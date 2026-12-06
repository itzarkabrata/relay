"""
trace.py - the run log. Every agent step writes one line: which agent ran, on what,
what it produced, how long it took, and whether its checks passed.

    tracer = Tracer(store, jsonl_path="outputs/trace.jsonl")
    with tracer.step("planner", day=0, input="brief_A_northstar.txt") as s:
        ...
        s.output = "plan v1: 2 trainings"
        s.note("LLM took 2 attempts")          # shown in the log
        s.fail("payer missing for Computer")   # marks the checks as failed (the run continues)
        s.llm = "gemini:gemini-3.5-flash-lite"

If the code inside raises, the step is logged as failed (with the error) and the
exception goes on, so a crash is never silent. The JSONL file is appended to
immediately, so you can watch it grow during a run, and it is what you show in the demo.
"""
from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from .models import TraceEntry

if TYPE_CHECKING:
    from .db import Store


class Step:
    """What the code inside a `with tracer.step(...)` block can fill in."""

    def __init__(self) -> None:
        self.output: str = ""
        self.ok: bool = True
        self.notes: list[str] = []
        self.llm: str | None = None

    def note(self, text: str) -> None:
        self.notes.append(text)

    def fail(self, text: str) -> None:
        self.ok = False
        self.notes.append(text)


class Tracer:
    def __init__(
        self,
        store: "Store | None" = None,
        *,
        run_id: str | None = None,
        jsonl_path: str | Path | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        self.store = store
        self.clock = clock
        self.run_id = run_id or f"run-{self.clock():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self.entries: list[TraceEntry] = []
        if self.jsonl_path:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, entry: TraceEntry) -> None:
        self.entries.append(entry)
        if self.store is not None:
            self.store.add_trace(entry)
        if self.jsonl_path is not None:
            with open(self.jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(json.loads(entry.model_dump_json()), ensure_ascii=False) + "\n")

    @contextmanager
    def step(self, agent: str, *, day: int | None = None, input: str = "") -> Iterator[Step]:
        s = Step()
        started, t0 = self.clock(), perf_counter()
        error: str | None = None
        try:
            yield s
        except BaseException as e:
            error = f"{type(e).__name__}: {e}"
            s.ok = False
            raise
        finally:
            self.record(TraceEntry(
                run_id=self.run_id, day=day, agent=agent, started_at=started,
                duration_ms=int((perf_counter() - t0) * 1000),
                input_summary=input[:300], output_summary=s.output[:500],
                checks_passed=s.ok, check_notes=[n[:300] for n in s.notes],
                llm_provider=s.llm, error=error))


@contextmanager
def step(tracer: Tracer | None, agent: str, *, day: int | None = None, input: str = "") -> Iterator[Step]:
    """Like tracer.step, but fine to call with tracer=None (then nothing is logged)."""
    if tracer is None:
        yield Step()
    else:
        with tracer.step(agent, day=day, input=input) as s:
            yield s