import csv
from datetime import date
from pathlib import Path

import pytest

from relay.models import (
    Attempt, AttemptKind, Batch, ConsentAnswer, KeyDates, Payer, PayerConsent,
    PlanVersion, Skill, Stage, TraineeState, TrackStage, TrackState, TrainingTrack, Vendor,
    AlertKind,
)
from relay.rules import (
    AttendanceStatus, Outcome, assign_vendor, check_attendance, check_payer_valid,
    compute_costs, decide_result, detect_risks, evaluate_drop, find_vendor_option,
    finalize_plan, sessions_planned, track_stage_names,
)

REF = Path(__file__).resolve().parents[1] / "data" / "reference"
pytestmark = pytest.mark.skipif(
    not (REF / "vendors.csv").exists(),
    reason="copy the data pack's reference/ folder into data/reference/ first",
)

INTERVIEW = date(2026, 11, 30)


def load_vendors() -> list[Vendor]:
    with open(REF / "vendors.csv", newline="", encoding="utf-8") as f:
        return [
            Vendor(
                vendor_id=r["vendor_id"], vendor_name=r["vendor_name"], city=r["city"],
                mode=r["mode"], skill=r["skill"],
                fee_per_trainee_inr=int(r["fee_per_trainee_inr"]),
                certification_offered=r["certification_offered"].strip().lower() == "yes",
                certification_fee_inr=int(r["certification_fee_inr"]) if r["certification_fee_inr"] else None,
                seats_per_batch=int(r["seats_per_batch"]), contact_email=r["contact_email"],
            )
            for r in csv.DictReader(f)
        ]


def load_batches() -> list[Batch]:
    with open(REF / "vendor_batches.csv", newline="", encoding="utf-8") as f:
        return [
            Batch(
                vendor_id=r["vendor_id"], skill=r["skill"], batch_code=r["batch_code"],
                start=date.fromisoformat(r["start"]), end=date.fromisoformat(r["end"]),
                sessions=r["sessions"], test_day=date.fromisoformat(r["test_day"]),
                seats_left=int(r["seats_left"]), notes=r["notes"],
            )
            for r in csv.DictReader(f)
        ]


VENDORS, BATCHES = load_vendors(), load_batches()


def northstar_v1() -> PlanVersion:
    common = dict(vendors=VENDORS, batches=BATCHES, headcount=20, city="Dankuni hub, Kolkata",
                  interview_date=INTERVIEW, not_before=date(2026, 11, 13))
    comp = find_vendor_option(skill=Skill.COMPUTER, need_certification=True,
                              preferred_vendor="SkillCraft", **common).chosen
    biz = find_vendor_option(skill=Skill.BUSINESS, **common).chosen
    tracks = [
        assign_vendor(TrainingTrack(skill=Skill.COMPUTER, payer=Payer.CLIENT, certification_required=True), comp),
        assign_vendor(TrainingTrack(skill=Skill.BUSINESS, payer=Payer.ABC), biz),
    ]
    return PlanVersion(project_code="NL-01", version=1, headcount=20,
                       key_dates=KeyDates(interview_date=INTERVIEW), tracks=tracks)


def track(**days) -> TrackState:
    return TrackState(trainee_id="T99", skill=Skill.COMPUTER, attendance_by_date=days)


# ---- vendor choice ----------------------------------------------------------
def test_northstar_picks_skillcraft_for_computer_and_biztalk_for_business():
    plan = northstar_v1()
    by_skill = {t.skill: t for t in plan.tracks}
    assert by_skill[Skill.COMPUTER].vendor_id == "V1" and by_skill[Skill.COMPUTER].batch_code == "SC-C-46"
    assert by_skill[Skill.BUSINESS].vendor_id == "V3" and by_skill[Skill.BUSINESS].batch_code == "BT-B-46"


def test_logic_on_day3_rejects_logicleap_and_picks_codenest():
    result = find_vendor_option(
        VENDORS, BATCHES, skill=Skill.LOGIC, headcount=20, city="Kolkata",
        interview_date=INTERVIEW, not_before=date(2026, 11, 18))
    assert result.chosen.batch.batch_code == "CN-L-48"
    text = " | ".join(result.rejected)
    assert "LL-L-48" in text and "12 seats" in text      # too few seats
    assert "LL-L-49" in text                               # too few seats and ends after the interview


def test_lumen_computer_needs_15_seats_in_bhubaneswar():
    kwargs = dict(skill=Skill.COMPUTER, city="Bhubaneswar", need_certification=True)
    assert find_vendor_option(VENDORS, BATCHES, headcount=15, **kwargs).chosen.vendor.vendor_id == "V5"
    assert find_vendor_option(VENDORS, BATCHES, headcount=16, **kwargs).chosen is None


# ---- money -------------------------------------------------------------------
def test_v1_costs_and_approval_limit():
    plan = northstar_v1()
    costs = compute_costs(plan.tracks, 20, certification_takers=17)
    assert costs.by_payer[Payer.ABC] == 40_000            # 20 x 2,000
    assert costs.by_payer[Payer.CLIENT] == 80_000 + 25_500   # 20 x 4,000 + 17 x 1,500
    assert costs.needs_account_lead_approval is False


def test_finalize_plan_v1_passes_all_checks():
    plan = northstar_v1()
    finalize_plan(plan, VENDORS, BATCHES)
    assert all(c.passed for c in plan.checks), [c.message for c in plan.checks if not c.passed]
    assert plan.abc_spend_inr == 40_000


def test_abc_paying_for_logic_needs_account_lead():
    plan = northstar_v1()
    logic = find_vendor_option(VENDORS, BATCHES, skill=Skill.LOGIC, headcount=20, city="Kolkata",
                               interview_date=INTERVIEW, not_before=date(2026, 11, 18)).chosen
    plan.tracks.append(assign_vendor(TrainingTrack(skill=Skill.LOGIC, payer=Payer.ABC), logic))
    costs = finalize_plan(plan, VENDORS, BATCHES)
    assert costs.abc_total_inr == 40_000 + 60_000
    assert plan.needs_account_lead_approval is True


def test_unassigned_payer_is_visible_not_hidden():
    plan = northstar_v1()
    logic = find_vendor_option(VENDORS, BATCHES, skill=Skill.LOGIC, headcount=20, city="Kolkata",
                               interview_date=INTERVIEW, not_before=date(2026, 11, 18)).chosen
    plan.tracks.append(assign_vendor(TrainingTrack(skill=Skill.LOGIC, payer=None), logic))
    costs = finalize_plan(plan, VENDORS, BATCHES)
    assert costs.unassigned_inr == 60_000
    assert any(c.check == "payer_valid" and not c.passed for c in plan.checks)
    assert any(c.check == "money_clarity" and not c.passed for c in plan.checks)


# ---- trainee-pays rule -------------------------------------------------------
def consent(tid, answer=ConsentAnswer.YES, max_fee=3000):
    return PayerConsent(trainee_id=tid, skill=Skill.LOGIC, answer=answer, max_fee_inr=max_fee)


def logic_track(fee):
    return TrainingTrack(skill=Skill.LOGIC, payer=Payer.TRAINEE, fee_per_trainee_inr=fee)


def test_trainee_cannot_pay_a_fee_above_3000_even_with_consent():
    ids = [f"T{i:02d}" for i in range(1, 21)]
    result = check_payer_valid(logic_track(3500), [consent(t) for t in ids], ids)
    assert result.passed is False and "3,000" in result.message


def test_only_six_yes_replies_is_not_enough_for_trainee_pay():
    ids = [f"T{i:02d}" for i in range(1, 21)]
    six = ["T01", "T06", "T08", "T10", "T13", "T19"]
    result = check_payer_valid(logic_track(3000), [consent(t) for t in six], ids)
    assert result.passed is False and "6 of 20" in result.message


def test_all_agree_up_to_3000_and_fee_is_3000_passes():
    ids = ["T01", "T02"]
    assert check_payer_valid(logic_track(3000), [consent(t) for t in ids], ids).passed is True


def test_consent_up_to_3000_does_not_cover_3500():
    ids = ["T01"]
    assert check_payer_valid(logic_track(3500), [consent("T01", max_fee=3000)], ids).passed is False


# ---- attendance ----------------------------------------------------------------
def test_nikhil_four_of_five_is_exactly_eighty_percent_and_eligible():
    t = track(**{"2026-11-16": False, "2026-11-17": True, "2026-11-18": True,
                 "2026-11-19": True, "2026-11-20": True})
    assert check_attendance(t).status == AttendanceStatus.ELIGIBLE


def test_business_with_three_sessions_needs_all_three():
    two_of_three = track(**{"2026-11-16": True, "2026-11-17": True, "2026-11-18": False})
    assert check_attendance(two_of_three).status == AttendanceStatus.NOT_ELIGIBLE


def test_lakshmi_conflicting_day_does_not_change_eligibility():
    t = track(**{"2026-11-16": True, "2026-11-17": None, "2026-11-18": True,
                 "2026-11-19": True, "2026-11-20": True})
    assert check_attendance(t).status == AttendanceStatus.ELIGIBLE


def test_conflict_that_decides_the_outcome_goes_to_review():
    t = track(**{"2026-11-16": True, "2026-11-17": None, "2026-11-18": True,
                 "2026-11-19": False, "2026-11-20": True})
    assert check_attendance(t).status == AttendanceStatus.NEEDS_REVIEW


def test_sessions_planned_counts_weekdays():
    by_code = {b.batch_code: b for b in BATCHES}
    assert sessions_planned(by_code["SC-C-46"]) == 5
    assert sessions_planned(by_code["BT-B-46"]) == 3


# ---- results ---------------------------------------------------------------------
FULL = {"2026-11-16": True, "2026-11-17": True, "2026-11-18": True, "2026-11-19": True, "2026-11-20": True}


def test_anup_scoring_exactly_60_passes_and_goes_to_certification():
    d = decide_result(track(**FULL), kind="test", on=date(2026, 11, 20), score=60,
                      certification_required=True)
    assert d.outcome == Outcome.PASS and d.target == TrackStage.CERT_PENDING and not d.needs_human


def test_mehul_48_fails_and_gets_a_free_retest_by_27_nov():
    d = decide_result(track(**FULL), kind="test", on=date(2026, 11, 20), score=48)
    assert d.outcome == Outcome.FAIL and d.target == TrackStage.RETEST_DUE
    assert d.retest_by == date(2026, 11, 27)


def test_farida_passes_the_retest():
    t = track(**FULL)
    d = decide_result(t, kind="retest", on=date(2026, 11, 20), score=68)
    assert d.target == TrackStage.TRAINING_COMPLETE


def test_zoya_missing_the_retest_needs_a_human_not_a_second_retest():
    d = decide_result(track(**FULL), kind="retest", on=date(2026, 11, 20), absent=True, valid_reason=True)
    assert d.target is None and d.needs_human is True and "second retest" in d.reason


def test_failing_the_retest_proposes_not_cleared_for_confirmation():
    d = decide_result(track(**FULL), kind="retest", on=date(2026, 11, 20), score=40)
    assert d.target == TrackStage.NOT_CLEARED and d.needs_human is True


def test_low_attendance_trainee_marked_absent_cannot_sit_the_test():
    t = track(**{"2026-11-16": True, "2026-11-17": False, "2026-11-18": False})
    d = decide_result(t, kind="test", on=date(2026, 11, 18), absent=True)
    assert d.outcome == Outcome.ABSENT and d.target is None and d.needs_human is False


# ---- drops and risks ---------------------------------------------------------------
def test_sourav_three_no_contact_days_and_two_nudges_proposes_a_drop():
    s = TraineeState(trainee_id="T03", consecutive_no_contact_days=3, nudges_sent=2)
    p = evaluate_drop(s)
    assert p.propose and p.needs_coordinator_confirmation


def test_two_days_is_not_enough_and_hearsay_is_never_passed_as_written_notice():
    s = TraineeState(trainee_id="T02", consecutive_no_contact_days=2, nudges_sent=2)
    assert evaluate_drop(s).propose is False        # hearsay -> caller does not set written_notice
    assert evaluate_drop(s, written_notice=True).propose is True


def test_riya_business_is_flagged_as_out_of_reach_already_on_tuesday():
    biz = TrackState(trainee_id="T02", skill=Skill.BUSINESS, stage=TrackStage.IN_TRAINING,
                     attendance_by_date={"2026-11-16": True, "2026-11-17": False})
    s = TraineeState(trainee_id="T02", tracks={Skill.BUSINESS: biz})
    kinds = {f.kind for f in detect_risks(s, {Skill.BUSINESS: 3})}
    assert AlertKind.LOW_ATTENDANCE in kinds


def test_failed_test_then_missed_retest_is_high_risk():
    comp = TrackState(
        trainee_id="T17", skill=Skill.BUSINESS, stage=TrackStage.RETEST_DUE,
        attempts=[Attempt(kind=AttemptKind.TEST, on=date(2026, 11, 18), score=59),
                  Attempt(kind=AttemptKind.RETEST, on=date(2026, 11, 20), absent=True)])
    s = TraineeState(trainee_id="T17", tracks={Skill.BUSINESS: comp})
    kinds = {f.kind for f in detect_risks(s)}
    assert AlertKind.RETEST_FAILED_OR_MISSED in kinds


def test_track_stage_names_include_certification_only_when_needed():
    assert "Certification exam" in track_stage_names(True)
    assert "Certification exam" not in track_stage_names(False)