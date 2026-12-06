"""One real call to whichever model .env selects. Run:  uv run python scripts/smoke_llm.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pydantic import BaseModel

from relay.llm import LLM, UNTRUSTED_RULE, LLMOutputError, LLMUnavailable, wrap_source


class Reading(BaseModel):
    writer: str | None
    is_written_notice_to_leave: bool
    quote: str


TEXT = "Hello Neha, I have joined another company. Please remove my name from the training. - Riya"  # my own sample, not from the pack

llm = LLM()
print("Using:", llm.label)
try:
    r = llm.structured(
        Reading,
        system=UNTRUSTED_RULE + " Say who wrote the text, whether it is a written notice to leave, and copy one exact quote.",
        user=wrap_source("sample_email.txt", TEXT),
        tag="smoke",
        check=lambda x: [] if x.quote in TEXT else ["quote must be copied exactly from the source"],
    )
    print(r.output)
    print(f"attempts={r.attempts}, {r.duration_ms} ms, notes={r.notes}")
except LLMUnavailable as e:
    print("MODEL UNAVAILABLE:", e)
except LLMOutputError as e:
    print("BAD OUTPUT:", e, e.notes)