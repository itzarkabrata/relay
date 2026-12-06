import re
from pathlib import Path

import pytest

from relay.db import Store
from relay.graph import ACCOUNT_LEAD, COORDINATOR, Relay
from relay.llm import LLM, LLMSettings
from relay.models import (
    Certainty, ConsentAnswer, DraftTrack, EventCandidate, EventCandidates, EventKind as K, KeyDates,
    MessageStatus, MessageText, Payer, PlanDraft, PlanStatus, ReviewKind, Skill, Stage, WorkMode,
)
from datetime import date

DATA = Path(__file__).resolve().parents[1] / "data"
pytestmark = pytest.mark.skipif(not (DATA / "updates").exists() or not (DATA / "briefs").exists(),
                                reason="copy the data pack into data/ first")

# ---- a scripted "model" that reads the real messages by looking for known sentences -----------------------
PHRASES = [  # (sentence in the message, kind, name as written, certainty, track, consent)
    ("Messaged Sourav on WhatsApp at 6pm", K.NUDGE_SENT, "Sourav", Certainty.CONFIRMED, None),
    ("no reply", K.NO_CONTACT, "Sourav", Certainty.CONFIRMED, None),
    ("Riya Sharma said on phone", K.CONTACT_MADE, "Riya Sharma", Certainty.CONFIRMED, None),
    ("my name was not on their list", K.ROSTER_CORRECTION, "Nikhil", Certainty.CONFIRMED, None),
    ("Riya dropped? confirm", K.HEARSAY_DROP, "Riya", Certainty.HEARSAY, None),
    ("Rahul not well, may skip tomorrow", K.MAYBE_ABSENT, "Rahul", Certainty.TENTATIVE, None),
    ("Sourav still not answering", K.NO_CONTACT, "Sourav", Certainty.CONFIRMED, None),
    ("2nd WhatsApp sent 11am", K.NUDGE_SENT, "Sourav", Certainty.CONFIRMED, None),
    ("Client wants Logic added", K.CLIENT_CHANGE_REQUEST, None, Certainty.CONFIRMED, None),
    ("Please add it for all trainees", K.CLIENT_CHANGE_REQUEST, None, Certainty.CONFIRMED, None),
    ("Rahul came today, fine", K.CONTACT_MADE, "Rahul", Certainty.CONFIRMED, None),
    ("Riya Sharma absent again, phone switched off", K.NO_CONTACT, "Riya Sharma", Certainty.CONFIRMED, None),
    ("Sourav: 3rd day no contact", K.NO_CONTACT, "Sourav", Certainty.CONFIRMED, None),
    ("she says she had a doctor's appointment", K.VALID_ABSENCE_REASON, "Zoya", Certainty.CONFIRMED, Skill.BUSINESS),
    ("Sourav: still nothing", K.NO_CONTACT, "Sourav", Certainty.CONFIRMED, None),
    ("Please remove my name from the training", K.WRITTEN_DROP_NOTICE, "Riya", Certainty.CONFIRMED, None),
]
REPLIES = {"Aditya Roy": "yes", "Rahul Verma": "yes", "Mohammed Arif": "unclear", "Puja Singh": "yes", "Kavya Iyer": "yes",
           "Shreya Bose": "yes", "Karan Malhotra": "no", "Moumita Das": "yes", "Vivek Tiwari": "unclear"}


def plan_a():
    return PlanDraft(
        work_mode=WorkMode.ON_SITE, work_location="Dankuni hub, Kolkata", headcount=20,
        key_dates=KeyDates(training_start=date(2026, 11, 16), interview_date=date(2026, 11, 30),
                           offers_by=date(2026, 12, 4), joining_date=date(2026, 12, 14)),
        tracks=[
            DraftTrack(skill=Skill.COMPUTER, certification_required=True, payer_hint=Payer.CLIENT,
                       vendor_preference="SkillCraft", rationale="Excel and SQL",
                       evidence_quote="Computer skills are a must (Excel and basic SQL for our inventory reports)",
                       payer_quote="We will pay for this one"),
            DraftTrack(skill=Skill.BUSINESS, certification_required=False, payer_hint=Payer.ABC, rationale="communication",
                       evidence_quote="Business skills (communication, email etiquette)", payer_quote="ABC as usual")])


def plan_change():
    return PlanDraft(headcount=20, tracks=[DraftTrack(
        skill=Skill.LOGIC, certification_required=False, payer_hint=Payer.TRAINEE, rationale="aptitude",
        evidence_quote="Logic training too (aptitude, problem solving)", payer_quote="The trainees can bear this cost")])


def plan_b():
    from relay.models import OpenQuestion
    return PlanDraft(work_location="Bhubaneswar", headcount=15, tracks=[
        DraftTrack(skill=Skill.COMPUTER, certification_required=False, rationale="should know computers well",
                   evidence_quote="They should know computers well"),
        DraftTrack(skill=Skill.BUSINESS, certification_required=False, rationale="good with customers on the phone",
                   evidence_quote="good with customers on the phone")],
        open_questions=[OpenQuestion(question="Which trainees need certification?", why_it_matters="adds a fee"),
                        OpenQuestion(question="Are our trainees ok with night shifts?", why_it_matters="client asked")])


class ScriptedModel:
    """Plays the model: planner answers, event lists found by sentence, and 'down' for message wording."""
    def __init__(self):
        self.calls = {"PlanDraft": 0, "EventCandidates": 0, "MessageText": 0}
        self.read_down = False

    def with_structured_output(self, schema):
        me = self

        class R:
            def invoke(self, messages):
                me.calls[schema.__name__] += 1
                system, user = messages[0][1], messages[1][1]
                if schema is PlanDraft:
                    if "brief_B_lumen" in user:
                        return plan_b()
                    return plan_change() if "CHANGE an existing" in system else plan_a()
                if schema is MessageText:
                    raise ConnectionError("503 unavailable")          # drafter falls back to its templates
                if me.read_down:
                    raise ConnectionError("503 unavailable")
                if "whatsapp" in user.lower()[:80]:
                    ev = [EventCandidate(kind=K.PAYER_CONSENT, trainee_mention=n, certainty=Certainty.CONFIRMED,
                                         note="replied", evidence_quote=f"{n}: " + re.search(rf"{n}: (.+)", user)[1].strip(),
                                         confidence=0.9, consent=ConsentAnswer(a))
                          for n, a in REPLIES.items() if re.search(rf"{n}: (.+)", user)]
                    return EventCandidates(events=ev)
                ev = [EventCandidate(kind=k, trainee_mention=name, certainty=c, track=t, note="x", evidence_quote=ph,
                                     confidence=0.9) for ph, k, name, c, t in PHRASES if ph in user]
                return EventCandidates(events=ev)
        return R()


def make(tmp_path):
    model = ScriptedModel()
    llm = LLM(LLMSettings(provider="gemini", max_retries=1, google_api_key="x"), model=model, sleep=lambda s: None)
    return Relay(DATA, Store(tmp_path / "t.db"), llm), model


def started(tmp_path):
    r, model = make(tmp_path)
    res = r.start_project()
    assert res.plan.status == PlanStatus.AWAITING_APPROVAL, [c.message for c in res.plan.checks if not c.passed]
    r.approve_plan(1, COORDINATOR)
    return r, model


# ---- plan lane --------------------------------------------------------------------------------------------
def test_a_day_cannot_run_before_a_plan_is_live(tmp_path):
    r, _ = make(tmp_path)
    r.start_project()
    with pytest.raises(RuntimeError):
        r.run_day(1)


def test_start_project_twice_makes_no_second_plan(tmp_path):
    r, model = make(tmp_path)
    r.start_project(); r.start_project()
    assert model.calls["PlanDraft"] == 1 and len(r.store.plan_versions("NL-01")) == 1


def test_a_plan_with_problems_cannot_be_approved(tmp_path):
    r, _ = started(tmp_path)
    r.run_day(1); r.run_day(2); r.run_day(3)
    with pytest.raises(ValueError, match="not awaiting approval"):
        r.approve_plan(2, COORDINATOR)                 # v2: trainees "pay" - blocked by the rules


# ---- the whole week -----------------------------------------------------------------------------------------
@pytest.fixture()
def week(tmp_path):
    r, model = started(tmp_path)
    return r, model, r.run_all()


def test_all_five_days_run_and_are_marked_done(week):
    r, _, results = week
    assert [x.day for x in results] == [1, 2, 3, 4, 5] and all(x.complete for x in results)
    assert r.store.days_done() == [1, 2, 3, 4, 5]
    assert results[3].repeated_files == ["skillcraft_attendance_2026-11-18_RESEND.csv"]


def test_the_traps_are_held_not_guessed(week):
    r, _, _ = week
    s = r.states()
    assert s["T02"].drop_proposed and "written" in s["T02"].drop_reason          # Riya: her own email, not the hearsay
    assert s["T03"].drop_proposed and "no contact" in s["T03"].drop_reason       # Sourav: rule b
    assert all(x.stage != Stage.DROPPED for x in s.values())                     # nobody is dropped without Neha
    assert s["T06"].tracks[Skill.COMPUTER].attendance_by_date["2026-11-19"] is True      # Rahul came; "may skip" was never an absence
    assert any(x.kind == ReviewKind.HEARSAY and "NOT a drop" in x.summary for x in r.store.review_items())
    assert any(x.kind == ReviewKind.DUPLICATE_ROW and x.trainee_id == "T15" for x in r.store.review_items())
    assert any(x.trainee_id == "T17" and x.kind == ReviewKind.POLICY_QUESTION for x in r.store.review_items())


def test_consents_are_saved_and_only_six_say_yes(week):
    r, _, _ = week
    yes = [c for c in r.consents() if c.answer == ConsentAnswer.YES]
    assert len(yes) == 6 and all(c.skill == Skill.LOGIC and c.max_fee_inr == 3000 for c in yes)


def test_day3_makes_plan_v2_with_an_impact_report_and_v1_keeps_running(week):
    r, _, results = week
    assert [p.version for p in r.store.plan_versions("NL-01")] == [1, 2]
    assert r.store.live_plan("NL-01").version == 1
    assert results[2].proposed_plan_version == 2 and results[2].impact.added_skills == ["Logic"]
    assert "also need it" in results[2].impact.headline
    assert all(x.proposed_plan_version is None for i, x in enumerate(results) if i != 2)      # asked twice, one version
    v2 = r.store.get_plan("NL-01", 2)
    assert v2.status == PlanStatus.DRAFT                                                     # trainee-pay is blocked
    why = next(c.message for c in v2.checks if c.check == "payer_valid" and not c.passed)
    assert "only 6 of 20" in why                                                             # re-checked after day 4's replies
    assert "Business: " in results[2].impact.headline


def test_each_day_drafts_messages_and_nothing_is_sent(week):
    r, _, _ = week
    drafts = r.store.drafts()
    assert drafts and all(d.status == MessageStatus.DRAFT for d in drafts)
    assert {d.audience.value for d in drafts} == {"trainee", "vendor", "client"}
    assert len({d.idempotency_key for d in drafts}) == len(drafts)


def test_running_a_finished_day_again_changes_nothing(week):
    r, _, _ = week
    before = ([s.model_dump_json() for s in r.store.all_trainees()], len(r.store.drafts()), len(r.store.alerts()))
    again = r.run_day(3)
    assert again.already_done
    assert before == ([s.model_dump_json() for s in r.store.all_trainees()], len(r.store.drafts()), len(r.store.alerts()))


def test_settling_the_payer_then_the_account_lead_approves_v2(week):
    r, _, _ = week
    v2 = r.decide_payer(2, Skill.LOGIC, Payer.ABC)
    assert v2.status == PlanStatus.AWAITING_APPROVAL and v2.abc_spend_inr == 100_000 and v2.needs_account_lead_approval
    with pytest.raises(PermissionError):
        r.approve_plan(2, COORDINATOR)                                   # over Rs 60,000: the account lead must approve
    impact = r.activate_plan(2, ACCOUNT_LEAD, "ok")
    assert r.store.live_plan("NL-01").version == 2 and r.store.get_plan("NL-01", 1).status == PlanStatus.SUPERSEDED
    assert impact.to_version == 2 and impact.trainees_checked >= 18
    assert [a.approver for a in r.store.approvals() if a.subject_id == "NL-01-v2"] == [ACCOUNT_LEAD]


# ---- humans decide messages and drops -------------------------------------------------------------------------
def test_a_message_goes_out_only_after_approval_and_only_once(week):
    r, _, _ = week
    d = r.store.drafts()[0]
    assert r.send_draft(d.draft_id) is False                              # not approved yet
    r.approve_draft(d.draft_id, COORDINATOR, edited_body="Edited by Neha")
    assert r.store.get_draft(d.draft_id).body == "Edited by Neha"
    assert r.send_draft(d.draft_id) is True and r.send_draft(d.draft_id) is False
    with pytest.raises(ValueError):
        r.approve_draft(d.draft_id)                                        # a sent message cannot change


def test_confirming_a_drop_is_the_only_way_to_drop(week):
    r, _, _ = week
    s = r.confirm_drop("T02", COORDINATOR, "email on file")
    assert s.stage == Stage.DROPPED and all(t.stage.value == "dropped" for t in s.tracks.values())
    with pytest.raises(ValueError):
        r.confirm_drop("T05")                                              # nothing was proposed for her


def test_declining_a_drop_restarts_the_count(week):
    r, _, _ = week
    s = r.decline_drop("T03", COORDINATOR, "family emergency, spoke to her father")
    assert not s.drop_proposed and s.consecutive_no_contact_days == 0 and s.stage != Stage.DROPPED


# ---- when things break -------------------------------------------------------------------------------------------
def test_model_down_leaves_the_day_open_and_a_later_run_reads_the_unread_files(tmp_path):
    r, model = started(tmp_path)
    r.run_day(1)
    model.read_down = True
    down = r.run_day(2)
    assert not down.complete and "coordinator_notes.txt" in down.failed_files
    assert 2 not in r.store.days_done()                                    # not marked done: it can be finished
    model.read_down = False
    up = r.run_day(2)
    assert up.complete and 2 in r.store.days_done() and up.new_events > 0
    assert any(e.kind == K.NUDGE_SENT for e in r.store.events(day=2))
    assert r.states()["T03"].nudges_sent == 1                              # counted once, not twice


def test_a_failure_while_saving_keeps_nothing_of_that_day(tmp_path):
    r, _ = started(tmp_path)
    r.run_day(1)
    before = [s.model_dump_json() for s in r.store.all_trainees()]
    hashes_before = dict(r.store.seen_hashes())
    def boom(_d): raise RuntimeError("disk full")
    r.store.add_draft = boom
    with pytest.raises(RuntimeError):
        r.run_day(2)
    assert 2 not in r.store.days_done() and before == [s.model_dump_json() for s in r.store.all_trainees()]
    assert r.store.events(day=2) == [] and r.store.seen_hashes() == hashes_before


def test_a_model_outage_on_the_first_plan_does_not_block_the_next_try(tmp_path):
    r, model = make(tmp_path)
    good = r.llm
    r.llm = LLM(LLMSettings(provider="off"))
    first = r.start_project()
    assert first.plan.tracks == [] and not first.used_model
    r.llm = good
    again = r.start_project()
    assert again.used_model and len(again.plan.tracks) == 2 and again.plan.status == PlanStatus.AWAITING_APPROVAL
    assert len(r.store.plan_versions("NL-01")) == 1                        # replaced, not duplicated