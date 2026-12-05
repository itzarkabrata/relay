from datetime import date, datetime, timezone

import pytest

from relay.db import Store
from relay.models import (
    Alert, AlertKind, AlertStatus, Approval, ApprovalSubject, Attempt, AttemptKind, Audience, Decision,
    EventKind, KeyDates, MessageDraft, MessageKind, MessageStatus, PlanStatus, PlanVersion, ReviewItem,
    ReviewKind, ReviewStatus, Skill, Source, Stage, TraceEntry, TraineeState, TrackStage, TrackState,
    UpdateEvent,
)


@pytest.fixture
def db():
    s = Store(":memory:")
    yield s
    s.close()


def event(eid="ev-1", **kw):
    base = dict(event_id=eid, day=2, event_date=date(2026, 11, 17), kind=EventKind.ATTENDANCE,
                trainee_id="T02", track=Skill.COMPUTER, present=False,
                source=Source(file="skillcraft_attendance_2026-11-17.csv", ref="row 3"))
    return UpdateEvent(**{**base, **kw})


def draft(key="nudge:T03:day2", did="d-1", **kw):
    base = dict(draft_id=did, idempotency_key=key, kind=MessageKind.TRAINEE_NUDGE, audience=Audience.TRAINEE,
                recipient_ref="T03", subject="Checking in", body="Hi, are you okay?", created_day=2)
    return MessageDraft(**{**base, **kw})


def plan(version, status=PlanStatus.DRAFT):
    return PlanVersion(project_code="NL-01", version=version, status=status, headcount=20,
                       key_dates=KeyDates(interview_date=date(2026, 11, 30)))


# ---- files and days (idempotency) --------------------------------------------------
def test_seen_hashes_round_trip_and_ignore_repeats(db):
    db.mark_files({"a.csv": "h1", "b.csv": "h2"}, day=1)
    db.mark_files({"a_RESEND.csv": "h1"}, day=4)             # same hash again: ignored
    assert db.seen_hashes() == {"h1": "a.csv", "h2": "b.csv"}   # the FIRST file name is kept


def test_days_done(db):
    db.mark_day_done(1); db.mark_day_done(2); db.mark_day_done(2)
    assert db.days_done() == [1, 2]


# ---- trainees: the full state survives a save and load ----------------------------------
def test_trainee_state_round_trip_with_tracks_and_computed_fields(db):
    track = TrackState(trainee_id="T12", skill=Skill.COMPUTER, stage=TrackStage.IN_TRAINING,
                       attendance_by_date={"2026-11-16": False, "2026-11-17": True, "2026-11-18": None,
                                           "2026-11-19": True, "2026-11-20": True},
                       attempts=[Attempt(kind=AttemptKind.TEST, on=date(2026, 11, 20), score=71)])
    st = TraineeState(trainee_id="T12", stage=Stage.IN_TRAINING, tracks={Skill.COMPUTER: track},
                      nudges_sent=1, last_contact_on=date(2026, 11, 17), tentative_flags=["may skip"])
    db.save_trainee(st)
    back = db.get_trainee("T12")
    assert back == st
    assert back.tracks[Skill.COMPUTER].sessions_attended == 3
    assert back.tracks[Skill.COMPUTER].unresolved_days == 1
    assert back.tracks[Skill.COMPUTER].attempts[0].score == 71
    assert db.get_trainee("T99") is None


def test_saving_a_trainee_again_updates_instead_of_duplicating(db):
    st = TraineeState(trainee_id="T01")
    db.save_trainee(st)
    st.stage = Stage.IN_TRAINING
    db.save_trainee(st)
    assert [t.stage for t in db.all_trainees()] == [Stage.IN_TRAINING]


# ---- events -------------------------------------------------------------------------
def test_same_event_twice_is_stored_once(db):
    assert db.add_event(event()) is True
    assert db.add_event(event()) is False
    assert len(db.events()) == 1


def test_event_filters_and_applied_flag(db):
    db.add_event(event("e1", day=1, trainee_id="T01"))
    db.add_event(event("e2", day=2, trainee_id="T02"))
    db.add_event(event("e3", day=2, trainee_id="T02", kind=EventKind.NUDGE_SENT))
    assert [e.event_id for e in db.events(day=2)] == ["e2", "e3"]
    assert [e.event_id for e in db.events(trainee_id="T02", kind="nudge_sent")] == ["e3"]
    assert len(db.events(applied=False)) == 3
    db.mark_event_applied("e2")
    assert [e.event_id for e in db.events(applied=True)] == ["e2"]
    assert db.events(applied=True)[0].applied is True


# ---- alerts and the review queue -----------------------------------------------------------
def test_alert_dedupes_and_can_be_closed(db):
    a = Alert(alert_id="al-1", day=2, kind=AlertKind.ABSENCE_STREAK, trainee_id="T02",
              reason="absent 2 days", rule="absences >= 2")
    assert db.add_alert(a) is True and db.add_alert(a) is False
    assert len(db.alerts(status=AlertStatus.OPEN)) == 1
    db.set_alert_status("al-1", AlertStatus.CLOSED)
    assert db.alerts(status=AlertStatus.OPEN) == []
    assert db.alerts(status=AlertStatus.CLOSED)[0].status == AlertStatus.CLOSED


def test_review_queue_open_then_resolved(db):
    item = ReviewItem(item_id="rv-1", kind=ReviewKind.DUPLICATE_ROW, day=2, trainee_id="T15", summary="Lakshmi twice")
    assert db.add_review_item(item) and not db.add_review_item(item)
    assert [i.item_id for i in db.review_items(status=ReviewStatus.OPEN)] == ["rv-1"]
    db.resolve_review_item("rv-1", "vendor says present")
    assert db.review_items(status=ReviewStatus.OPEN) == []
    done = db.review_items(status=ReviewStatus.RESOLVED)[0]
    assert done.resolution == "vendor says present"


# ---- message drafts: never duplicated, never sent twice -----------------------------------------
def test_same_message_cannot_be_drafted_twice(db):
    assert db.add_draft(draft()) is True
    assert db.add_draft(draft(did="d-2")) is False          # different id, same idempotency_key
    assert len(db.drafts()) == 1


def test_only_an_approved_draft_can_be_sent_and_only_once(db):
    db.add_draft(draft())
    assert db.mark_sent("d-1") is False                      # still a draft: not approved
    assert db.set_draft_status("d-1", MessageStatus.APPROVED) is True
    assert db.mark_sent("d-1") is True
    assert db.mark_sent("d-1") is False                      # already sent: no second send
    assert db.get_draft("d-1").status == MessageStatus.SENT


def test_a_rejected_draft_cannot_be_sent(db):
    db.add_draft(draft())
    db.set_draft_status("d-1", MessageStatus.REJECTED)
    assert db.mark_sent("d-1") is False


def test_editing_the_body_while_approving_is_kept_and_a_sent_draft_is_frozen(db):
    db.add_draft(draft())
    db.set_draft_status("d-1", MessageStatus.APPROVED, body="Edited by Neha")
    assert db.get_draft("d-1").body == "Edited by Neha"
    db.mark_sent("d-1")
    assert db.set_draft_status("d-1", MessageStatus.DRAFT, body="changed after sending") is False
    assert db.get_draft("d-1").body == "Edited by Neha"


# ---- plans: versions are never edited in place -----------------------------------------------------
def test_new_live_plan_supersedes_the_old_one(db):
    db.save_plan(plan(1)); db.save_plan(plan(2))
    db.make_plan_live("NL-01", 1)
    assert db.live_plan("NL-01").version == 1
    v2 = db.make_plan_live("NL-01", 2)
    assert v2.supersedes == 1 and db.live_plan("NL-01").version == 2
    assert [(p.version, p.status) for p in db.plan_versions("NL-01")] == [(1, PlanStatus.SUPERSEDED), (2, PlanStatus.LIVE)]


def test_making_a_missing_plan_live_fails_cleanly(db):
    with pytest.raises(KeyError):
        db.make_plan_live("NL-01", 7)


# ---- approvals, trace, cache ---------------------------------------------------------------------------
def test_approvals_are_logged_once_per_id(db):
    a = Approval(approval_id="ap-1", subject_type=ApprovalSubject.PLAN, subject_id="NL-01:v1",
                 decision=Decision.APPROVED, approver="account_lead",
                 decided_at=datetime(2026, 11, 13, 10, 0, tzinfo=timezone.utc))
    assert db.add_approval(a) and not db.add_approval(a)
    assert len(db.approvals(ApprovalSubject.PLAN)) == 1 and db.approvals(ApprovalSubject.DROP) == []


def test_trace_is_ordered_and_exports_one_json_line_per_step(db, tmp_path):
    for i, agent in enumerate(["ingest", "matcher", "reader"]):
        db.add_trace(TraceEntry(run_id="r1", day=2, agent=agent, started_at=datetime(2026, 11, 17, 18, i),
                                duration_ms=10 + i, input_summary="in", output_summary="out", checks_passed=i != 2,
                                check_notes=["ok"] if i != 2 else ["bad json"], llm_provider="gemini" if i == 2 else None))
    assert [t.agent for t in db.trace_entries(day=2)] == ["ingest", "matcher", "reader"]
    out = tmp_path / "trace.jsonl"
    assert db.export_trace_jsonl(out) == 3
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and '"agent": "reader"' in lines[2] and '"checks_passed": false' in lines[2]


def test_model_cache_keeps_the_first_answer(db):
    assert db.cache_get("k") is None
    db.cache_put("k", '{"a": 1}')
    db.cache_put("k", '{"a": 2}')
    assert db.cache_get("k") == '{"a": 1}'


# ---- atomic days and persistence ---------------------------------------------------------------------------
def test_a_failed_day_leaves_nothing_behind(db):
    with pytest.raises(RuntimeError):
        with db.transaction():
            db.add_event(event("e1"))
            db.save_trainee(TraineeState(trainee_id="T02", stage=Stage.IN_TRAINING))
            db.mark_files({"x.csv": "hx"}, day=2)
            raise RuntimeError("model crashed halfway through the day")
    assert db.events() == [] and db.all_trainees() == [] and db.seen_hashes() == {}


def test_a_successful_day_is_kept_together(db):
    with db.transaction():
        db.add_event(event("e1"))
        db.save_trainee(TraineeState(trainee_id="T02"))
        with db.transaction():                                 # nested use joins the outer one
            db.mark_day_done(2)
    assert len(db.events()) == 1 and len(db.all_trainees()) == 1 and db.days_done() == [2]


def test_data_survives_closing_and_reopening_the_file(tmp_path):
    path = tmp_path / "sub" / "relay.db"
    with Store(path) as s:
        s.add_event(event()); s.add_draft(draft()); s.save_plan(plan(1))
    with Store(path) as s:
        assert len(s.events()) == 1 and len(s.drafts()) == 1 and s.get_plan("NL-01", 1).headcount == 20
        assert s.add_event(event()) is False                  # still remembers it, so a re-run adds nothing