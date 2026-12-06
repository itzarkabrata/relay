from datetime import date
from pathlib import Path

import pytest

from fakes import fake_llm
from relay.db import Store
from relay.drafter import (
    SENDER, draft_client_questions, draft_client_summary, draft_day_messages, draft_retest_notices,
    draft_trainee_nudges, draft_vendor_escalations, nudge_targets, status_snapshot, vendor_for_file,
)
from relay.ingest import load_batches, load_roster, load_vendors
from relay.llm import LLM, LLMSettings
from relay.models import (
    Alert, AlertKind, Attempt, AttemptKind, Audience, KeyDates, MessageStatus, MessageText, OpenQuestion, Payer,
    PlanVersion, ReviewItem, ReviewKind, Severity, Skill, Source, Stage, TraineeState, TrackStage, TrackState,
    TrainingTrack,
)
from relay.trace import Tracer

DATA = Path(__file__).resolve().parents[1] / "data"
pytestmark = pytest.mark.skipif(not (DATA / "roster").exists() or not (DATA / "reference" / "vendors.csv").exists(),
                                reason="copy the data pack into data/ first")
if (DATA / "roster").exists():
    ROSTER, VENDORS = load_roster(DATA), load_vendors(DATA)
ON = date(2026, 11, 19)


def alert(tid, kind, sev=Severity.WARN, aid=None):
    return Alert(alert_id=aid or f"al-{tid}-{kind.value}", day=4, kind=kind, severity=sev, trainee_id=tid,
                 reason="r", rule="x")


def states(**over):
    s = {f"T{i:02d}": TraineeState(trainee_id=f"T{i:02d}") for i in range(1, 21)}
    for k, v in over.items():
        s[k] = v
    return s


def msg(subject="Checking in", body="Hi Sourav,\n\nPlease reply today.\n\n" + SENDER):
    return MessageText(subject=subject, body=body)


def plan():
    return PlanVersion(project_code="NL-01", version=1, headcount=20, key_dates=KeyDates(), tracks=[
        TrainingTrack(skill=Skill.BUSINESS, payer=Payer.ABC, fee_per_trainee_inr=2000)])


# ---- who gets a nudge ---------------------------------------------------------------------
def test_nudge_goes_to_quiet_active_trainees_only():
    st = states()
    st["T02"].drop_proposed = True                       # Neha is deciding: no nudge
    st["T04"].stage = Stage.DROPPED
    alerts = [alert("T03", AlertKind.NO_REPLY), alert("T02", AlertKind.NO_REPLY), alert("T04", AlertKind.NO_REPLY),
              alert("T05", AlertKind.TEST_FAILED)]
    assert nudge_targets(alerts, st) == ["T03"]


def test_template_nudge_when_the_model_is_off():
    d = draft_trainee_nudges([alert("T03", AlertKind.NO_REPLY)], states(), ROSTER, 4, llm=None)[0]
    assert (d.generated_by, d.status, d.audience, d.recipient_ref) == ("template", MessageStatus.DRAFT, Audience.TRAINEE, "T03")
    assert "Sourav" in d.body and "Pal" not in d.body and "drop" not in d.body.lower()
    assert d.idempotency_key == "nudge|T03|d4" and d.based_on_alerts == ["al-T03-no_reply"]


def test_model_wording_is_used_when_it_passes_the_check():
    llm = fake_llm([msg()])
    d = draft_trainee_nudges([alert("T03", AlertKind.NO_REPLY)], states(), ROSTER, 4, llm=llm)[0]
    assert d.generated_by == "llm" and d.body.startswith("Hi Sourav")


def test_wording_that_invents_a_number_is_rejected_and_retried():
    bad = msg(body="Hi Sourav, you have 5 days left. " + SENDER)
    llm = fake_llm([bad, msg()])
    d = draft_trainee_nudges([alert("T03", AlertKind.NO_REPLY)], states(), ROSTER, 4, llm=llm)[0]
    assert d.generated_by == "llm" and "numbers not in the facts: 5" in llm._model.prompts[1]


def test_threatening_a_drop_to_a_trainee_is_rejected():
    llm = fake_llm([msg(body="Hi Sourav, you will be dropped. " + SENDER), msg()])
    draft_trainee_nudges([alert("T03", AlertKind.NO_REPLY)], states(), ROSTER, 4, llm=llm)
    assert "do not mention dropping" in llm._model.prompts[1]


def test_a_model_that_keeps_failing_falls_back_to_the_template():
    bad = msg(body="Hi Sourav, 77 days " + SENDER)
    llm = fake_llm([bad, bad, bad])
    tracer = Tracer()
    d = draft_trainee_nudges([alert("T03", AlertKind.NO_REPLY)], states(), ROSTER, 4, llm=llm, tracer=tracer)[0]
    assert d.generated_by == "template"
    assert any("used template" in n for n in tracer.entries[0].check_notes)


def test_model_switched_off_still_gives_a_draft():
    llm = LLM(LLMSettings(provider="off"))
    d = draft_trainee_nudges([alert("T03", AlertKind.NO_REPLY)], states(), ROSTER, 4, llm=llm)[0]
    assert d.generated_by == "template"


# ---- retest notices ------------------------------------------------------------------------
def retest_state(tid="T04", skill=Skill.COMPUTER, score=48.0):
    tr = TrackState(trainee_id=tid, skill=skill, stage=TrackStage.RETEST_DUE,
                    attempts=[Attempt(kind=AttemptKind.TEST, on=date(2026, 11, 20), score=score)])
    return TraineeState(trainee_id=tid, tracks={skill: tr})


def test_retest_notice_has_the_deadline_from_code_and_no_score():
    st = states(T04=retest_state())
    d = draft_retest_notices([], st, ROSTER, 5, llm=None)
    assert len(d) == 1 and d[0].recipient_ref == "T04"
    assert "27 Nov" in d[0].body and "Computer" in d[0].body and "48" not in d[0].body
    assert d[0].idempotency_key == "retest|T04|Computer"


def test_no_retest_notice_after_the_retest_was_used():
    st = states(T04=retest_state())
    st["T04"].tracks[Skill.COMPUTER].attempts.append(Attempt(kind=AttemptKind.RETEST, on=date(2026, 11, 25), absent=True))
    assert draft_retest_notices([], st, ROSTER, 6, llm=None) == []


def test_model_must_state_the_retest_date():
    st = states(T04=retest_state())
    llm = fake_llm([msg(subject="Retest", body="Hi Mehul, retest Computer soon. " + SENDER),
                    msg(subject="Retest", body="Hi Mehul, Computer retest by 27 Nov. " + SENDER)])
    d = draft_retest_notices([], st, ROSTER, 5, llm=llm)
    assert d[0].generated_by == "llm" and "must mention '27 Nov'" in llm._model.prompts[1]


# ---- vendor escalations ---------------------------------------------------------------------
def dup_item():
    return ReviewItem(item_id="rv-1", kind=ReviewKind.DUPLICATE_ROW, day=2, trainee_id="T15", summary="x",
                      evidence=[Source(file="skillcraft_attendance_2026-11-17.csv")])


def missing_item():
    return ReviewItem(item_id="rv-2", kind=ReviewKind.MISSING_FROM_SHEET, day=1, summary="roster trainees not on this sheet: T12.",
                      evidence=[Source(file="skillcraft_attendance_2026-11-16.csv")])


def test_vendor_is_found_from_the_file_name():
    assert vendor_for_file("biztalk_attendance_2026-11-16.csv", VENDORS).vendor_id == "V3"
    assert vendor_for_file("skillcraft_x.csv", VENDORS).vendor_id == "V1"
    assert vendor_for_file("unknown.csv", VENDORS) is None


def test_lakshmi_and_nikhil_become_one_skillcraft_email_with_names_not_ids():
    d = draft_vendor_escalations([dup_item(), missing_item()], VENDORS, ROSTER, 2, llm=None)
    assert len(d) == 1 and d[0].recipient_ref == "V1" and d[0].audience == Audience.VENDOR
    b = d[0].body
    assert "Lakshmi Nair" in b and "17 Nov" in b and "Nikhil Prasad" in b and "16 Nov" in b
    assert "T15" not in b and "T12" not in b and "@" not in b


def test_resolved_review_items_do_not_escalate():
    it = dup_item()
    it.status = "resolved"
    assert draft_vendor_escalations([it], VENDORS, ROSTER, 2, llm=None) == []


# ---- client summary --------------------------------------------------------------------------
def test_summary_counts_come_from_the_state_and_hide_unconfirmed_drops():
    st = states()
    st["T02"].drop_proposed = True
    st["T01"].stage = Stage.DROPPED
    for t in ("T03", "T05"):
        st[t].tracks[Skill.BUSINESS] = TrackState(trainee_id=t, skill=Skill.BUSINESS, stage=TrackStage.TRAINING_COMPLETE)
    snap = status_snapshot(st, plan(), [alert("T03", AlertKind.NO_REPLY, Severity.HIGH)], [], 4)
    assert snap.stuck == 1 and snap.confirmed_dropped == 1 and snap.per_track["Business"]["training_complete"] == 2
    assert snap.cost_by_payer["ABC"] == 40_000
    d = draft_client_summary(snap, ON, "Northstar Logistics", llm=None)
    assert d.audience == Audience.CLIENT and "Rs 40,000" in d.body and "19 Nov" in d.body
    assert "proposed" not in d.body.lower() and d.idempotency_key == "summary|d4|v1"


def test_summary_wording_cannot_change_the_numbers():
    snap = status_snapshot(states(), plan(), [], [], 4)
    llm = fake_llm([msg("Status 19 Nov", "Hello, on 19 Nov all 99 trainees are fine. " + SENDER),
                    msg("Status 19 Nov", "Hello, status on 19 Nov is on track. " + SENDER)])
    d = draft_client_summary(snap, ON, "Northstar Logistics", llm=llm)
    assert d.generated_by == "llm" and "numbers not in the facts: 99" in llm._model.prompts[1]


def test_client_questions_are_listed_from_the_plan():
    p = plan()
    assert draft_client_questions(p, "Lumen") is None
    p.open_questions = [OpenQuestion(question="Who pays for Logic?", why_it_matters="every training needs one payer")]
    d = draft_client_questions(p, "Lumen")
    assert "1. Who pays for Logic?" in d.body and d.generated_by == "template"


# ---- the whole day, and the database -----------------------------------------------------------
def test_a_day_drafts_each_kind_and_the_database_ignores_a_second_run(tmp_path):
    st = states(T04=retest_state())
    alerts = [alert("T03", AlertKind.NO_REPLY, Severity.HIGH)]
    args = dict(day=4, on=ON, alerts=alerts, review_items=[dup_item()], states=st, plan=plan(), roster=ROSTER,
                vendors=VENDORS, client_name="Northstar Logistics", llm=None)
    first, second = draft_day_messages(**args), draft_day_messages(**args)
    assert {d.audience for d in first} == {Audience.TRAINEE, Audience.VENDOR, Audience.CLIENT}
    assert [d.draft_id for d in first] == [d.draft_id for d in second]
    store = Store(tmp_path / "t.db")
    assert all(store.add_draft(d) for d in first)
    assert not any(store.add_draft(d) for d in second)
    assert len(store.drafts()) == len(first)
    assert all(d.status == MessageStatus.DRAFT for d in store.drafts())


# ---- which messages may the model word (free-tier friendly default) -----------------------------------------------------
def _day(scope):
    st = states(T04=retest_state())
    llm = fake_llm([msg(subject="Status 19 Nov", body="Hello, status on 19 Nov is on track. " + SENDER)] * 20)
    ds = draft_day_messages(day=4, on=ON, alerts=[alert("T03", AlertKind.NO_REPLY, Severity.HIGH)],
                            review_items=[dup_item()], states=st, plan=plan(), roster=ROSTER, vendors=VENDORS,
                            client_name="Northstar Logistics", llm=llm, llm_scope=scope)
    return ds, llm


def test_summary_scope_words_only_the_client_summary_with_the_model():
    ds, llm = _day("summary")
    assert {d.audience.value: d.generated_by for d in ds if d.audience != Audience.TRAINEE}["client"] == "llm"
    assert all(d.generated_by == "template" for d in ds if d.audience != Audience.CLIENT)
    assert len(llm._model.prompts) == 1                       # one model call for the whole day


def test_none_scope_uses_templates_only_and_all_scope_uses_the_model_everywhere():
    ds, llm = _day("none")
    assert {d.generated_by for d in ds} == {"template"} and llm._model.prompts == []
    ds, llm = _day("all")
    assert len(llm._model.prompts) >= 4
    with pytest.raises(ValueError):
        _day("everything")