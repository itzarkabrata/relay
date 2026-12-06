import json
from datetime import datetime, timezone

import pytest

from relay.db import Store
from relay.trace import Tracer, step

FIXED = datetime(2026, 11, 16, 18, 0, tzinfo=timezone.utc)


def test_a_step_is_recorded_with_its_details(tmp_path):
    with Store(":memory:") as db:
        t = Tracer(db, run_id="r1", jsonl_path=tmp_path / "trace.jsonl", clock=lambda: FIXED)
        with t.step("planner", day=0, input="brief_A") as s:
            s.output = "plan v1"
            s.note("took 2 attempts")
            s.llm = "gemini:flash"
        e = db.trace_entries()[0]
        assert (e.run_id, e.agent, e.day, e.input_summary, e.output_summary) == ("r1", "planner", 0, "brief_A", "plan v1")
        assert e.checks_passed and e.check_notes == ["took 2 attempts"] and e.llm_provider == "gemini:flash"
        assert e.error is None and e.duration_ms >= 0


def test_a_failed_check_is_logged_but_the_run_continues():
    t = Tracer(clock=lambda: FIXED)
    with t.step("rules") as s:
        s.fail("payer missing for Computer")
    assert t.entries[0].checks_passed is False and t.entries[0].check_notes == ["payer missing for Computer"]


def test_a_crash_is_logged_with_the_error_and_still_raised():
    t = Tracer(clock=lambda: FIXED)
    with pytest.raises(RuntimeError):
        with t.step("reader", day=2):
            raise RuntimeError("model fell over")
    e = t.entries[0]
    assert e.checks_passed is False and e.error == "RuntimeError: model fell over"


def test_jsonl_has_one_readable_line_per_step_and_grows_as_it_runs(tmp_path):
    path = tmp_path / "out" / "trace.jsonl"
    t = Tracer(run_id="r1", jsonl_path=path, clock=lambda: FIXED)
    with t.step("ingest", day=1):
        pass
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1      # already on disk
    with t.step("matcher", day=1) as s:
        s.fail("one name unmatched")
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert [l["agent"] for l in lines] == ["ingest", "matcher"] and lines[1]["checks_passed"] is False


def test_the_module_helper_works_without_a_tracer():
    with step(None, "planner") as s:
        s.output = "nothing is logged, nothing crashes"
    assert s.output


def test_one_run_id_is_shared_by_all_steps():
    t = Tracer(clock=lambda: FIXED)
    with t.step("a"): pass
    with t.step("b"): pass
    assert len({e.run_id for e in t.entries}) == 1 and t.run_id.startswith("run-20261116")