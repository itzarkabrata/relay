"""Read every message of the 5 days with the real model from .env, and compare with what the pack implies.
Run:  uv run python scripts/smoke_reader.py
(EXPECTED is my own reading of the files, not an official answer key. Extra 'other' events are ignored.)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from relay.ingest import list_days, load_batches, load_day, load_roster, load_vendors
from relay.llm import LLM
from relay.matching import match_sheet, resolve_attendance
from relay.reader import read_text_doc
from relay.trace import Tracer

DATA = Path(__file__).resolve().parents[1] / "data"

EXPECTED = {
    (1, "coordinator_notes.txt"): set(),
    (2, "coordinator_notes.txt"): {("nudge_sent", "T03"), ("no_contact", "T03"), ("contact_made", "T02")},
    (2, "email_from_trainee.txt"): {("roster_correction", "T12")},
    (3, "coordinator_notes.txt"): {("hearsay_drop", None), ("maybe_absent", "T06"), ("no_contact", "T03"),
                                   ("nudge_sent", "T03"), ("client_change_request", None)},
    (3, "email_from_client.txt"): {("client_change_request", None)},
    (4, "coordinator_notes.txt"): {("contact_made", "T06"), ("no_contact", "T02"), ("no_contact", "T03"),
                                   ("vendor_notice", None)},
    (4, "email_from_vendor_codenest.txt"): {("vendor_notice", None)},
    (4, "email_from_vendor_logicleap.txt"): {("vendor_notice", None)},
    (4, "email_from_vendor_skillcraft.txt"): {("roster_correction", "T12"), ("vendor_notice", None)},
    (4, "whatsapp_replies_logic_fee.txt"): {("payer_consent", t) for t in
                                            ("T01", "T06", "T07", "T08", "T10", "T13", "T18", "T19", "T20")},
    (5, "coordinator_notes.txt"): {("valid_absence_reason", "T17"), ("no_contact", "T03")},
    (5, "email_from_trainee.txt"): {("written_drop_notice", "T02")},
}
WANT_CONSENT = {"T01": "yes", "T06": "yes", "T07": "unclear", "T08": "yes", "T10": "yes",
                "T13": "yes", "T18": "unclear", "T19": "yes", "T20": "no"}

vendors, batches, roster = load_vendors(DATA), load_batches(DATA), load_roster(DATA)
llm = LLM()
tracer = Tracer(jsonl_path="outputs/trace.jsonl")
print("Using:", llm.label)

right = total = 0
for n, on, folder in list_days(DATA / "updates"):
    day = load_day(folder, n, on, vendors=vendors, batches=batches)
    absent = set()
    for sheet in day.attendance:
        att = resolve_attendance(match_sheet(sheet.rows, roster))
        absent |= {t for t, present in att.items() if present is False}
    for doc in day.texts:
        res = read_text_doc(doc, day=n, llm=llm, trainees=roster, absent_ids=absent, tracer=tracer)
        got = {(e.kind.value, e.trainee_id) for e in res.events if e.kind.value != "other"}
        want = EXPECTED.get((n, doc.file), set())
        missing, extra = want - got, got - want
        total += 1
        right += not missing and not extra and res.used_model
        print(f"\n--- day {n} / {doc.file}: {'OK' if not missing and not extra and res.used_model else 'DIFFERENT'}"
              f"  (model used={res.used_model}, attempts={res.attempts})")
        for e in res.events:
            flag = "  <-- REVIEW" if e.needs_review else ""
            print(f"   {e.kind.value:22} {str(e.trainee_id):5} {e.certainty.value:9} conf={e.confidence:.2f}  \"{e.source.quote}\"{flag}")
        for m in sorted(missing, key=str):
            print("   MISSING:", m)
        for x in sorted(extra, key=str):
            print("   EXTRA:  ", x)
        for item in res.review_items:
            print("   QUEUE:  ", item.kind.value, "|", item.summary[:150])
        for note in res.notes:
            print("   note:   ", note[:160])
        if res.consents:
            got_c = {c.trainee_id: c.answer.value for c in res.consents}
            print("   consents:", got_c, "| fee:", {c.max_fee_inr for c in res.consents}, "| skill:", {c.skill.value for c in res.consents})
            print("   consents match expected:", got_c == WANT_CONSENT)

print(f"\n{right} of {total} messages read exactly as expected. Trace written to outputs/trace.jsonl")