"""Run both briefs through the real model from .env.   uv run python scripts/smoke_planner.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from relay.ingest import load_batches, load_brief, load_vendors
from relay.llm import LLM
from relay.planner import draft_plan
from relay.trace import Tracer

DATA = Path(__file__).resolve().parents[1] / "data"
vendors, batches = load_vendors(DATA), load_batches(DATA)
llm = LLM()
tracer = Tracer(jsonl_path="outputs/trace.jsonl")
print("Using:", llm.label)

for name, code in (("brief_A_northstar.txt", "NL-01"), ("brief_B_lumen.txt", "LH-01")):
    res = draft_plan(load_brief(DATA / "briefs" / name), source_name=name, project_code=code,
                     llm=llm, vendors=vendors, batches=batches, tracer=tracer)
    p = res.plan
    print(f"\n=== {name}: status={p.status.value}, model used={res.used_model}, attempts={res.attempts}")
    for t in p.tracks:
        print(f"  {t.skill.value}: payer={t.payer}, vendor={t.vendor_name} {t.batch_code}, fee={t.fee_per_trainee_inr}, cert={t.certification_required}")
        print(f"     because: {t.source.quote if t.source else None}")
    print(f"  ABC spend: Rs {p.abc_spend_inr}")
    for q in p.open_questions:
        print("  ASK:", q.question)
    for c in p.checks:
        if not c.passed:
            print("  CHECK FAILED:", c.message)
    for n in res.notes:
        print("  model note:", n)
print("\nTrace written to outputs/trace.jsonl")