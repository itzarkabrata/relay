"""
rules.py - every rule that can be written as code, is written as code.

Nothing in this file calls an LLM. The planner and the daily runner call these
functions as tools, and their answers (CheckResult, ResultDecision, ...) are
what the human sees. Facts come from the handbook (how_we_run_projects.md) and
the payer rules (payer_rules.md); thresholds that WE chose are marked with why.
"""
from collections.abc import Iterable
from datetime import date, timedelta
from enum import StrEnum

from pydantic import BaseModel, Field

from .models import (
    AlertKind, Batch, CheckResult, ConsentAnswer, KeyDates, Payer, PayerConsent,
    PlanVersion, Severity, Skill, Stage, TraineeState, TrackStage, TrackState,
    TrainingTrack, Vendor,
)
from .state_machine import FINAL_TRACK_STAGES, after_test_pass_target

# ----------------------------------------------------------------------------
# Numbers that come straight from the pack (hard rules)
# ----------------------------------------------------------------------------
PASS_MARK = 60                    # handbook: pass mark is 60 out of 100
MIN_ATTENDANCE_PCT = 80           # handbook: attend at least 80% of sessions held
RETEST_WINDOW_DAYS = 7            # handbook: one free retest within 7 days
MAX_RETESTS = 1                   # payer rule 7: a second retest is not allowed
TRAINEE_MAX_FEE_INR = 3000        # payer rule 2: trainee may pay only if fee <= 3,000
ABC_SPEND_LIMIT_INR = 60000       # payer rule 5: above this the account lead approves
NO_CONTACT_DAYS_FOR_DROP = 3      # handbook: 3 working days in a row with no contact ...
NUDGES_BEFORE_DROP = 2            # ... after at least two nudges

# ----------------------------------------------------------------------------
# Thresholds WE chose for "stuck / at risk" (and why)
# ----------------------------------------------------------------------------
# 2 absences in a row = warn: a 3-session training (Business) already cannot
# reach 80% after 2 misses, so waiting for a 3rd would be too late.
ABSENCE_STREAK_WARN = 2
# 3 in a row = high: the coordinator should phone the trainee today.
ABSENCE_STREAK_HIGH = 3
# 2 working days with no reply ~ the "48 hours" idea. Updates arrive daily, so
# we count days, not hours.
NO_REPLY_DAYS_WARN = 2


def _inr(amount: int) -> str:
    return f"Rs {amount:,}"


def _ok(check: str, message: str, track: Skill | None = None,
        severity: Severity = Severity.INFO) -> CheckResult:
    return CheckResult(check=check, track=track, passed=True, message=message, severity=severity)


def _fail(check: str, message: str, track: Skill | None = None,
          severity: Severity = Severity.HIGH) -> CheckResult:
    return CheckResult(check=check, track=track, passed=False, message=message, severity=severity)


# ============================================================================
# A. PLAN RULES (tools the planner calls; code decides, not the model)
# ============================================================================
def required_skills(plan: PlanVersion) -> list[Skill]:
    return [t.skill for t in plan.tracks if t.required]


def default_payer_for(skill: Skill, payer_hint: Payer | None) -> Payer | None:
    """The brief's payer if it states one; ABC for Business (rule 3); else unknown."""
    if payer_hint is not None:
        return payer_hint
    if skill == Skill.BUSINESS:
        return Payer.ABC
    return None


def track_stage_names(certification_required: bool) -> list[str]:
    stages = ["Enrolled", "In training", "Test (and one free retest)", "Training complete"]
    if certification_required:
        stages.append("Certification exam")
    return stages


def sessions_planned(batch: Batch) -> int:
    """Weekdays from start to end inclusive (Mon-Fri batches: 5 days, or 3 for Mon-Wed)."""
    day, count = batch.start, 0
    while day <= batch.end:
        if day.weekday() < 5:
            count += 1
        day += timedelta(days=1)
    return count


class VendorOption(BaseModel):
    vendor: Vendor
    batch: Batch
    why: str


class VendorSearch(BaseModel):
    chosen: VendorOption | None
    rejected: list[str] = Field(default_factory=list)   # plain-language reasons


def _city_matches(vendor: Vendor, city: str | None) -> bool:
    if vendor.mode == "online" or not city:
        return True
    a, b = vendor.city.casefold(), city.casefold()
    return a in b or b in a


def find_vendor_option(
    vendors: Iterable[Vendor],
    batches: Iterable[Batch],
    *,
    skill: Skill,
    headcount: int,
    city: str | None = None,
    need_certification: bool = False,
    interview_date: date | None = None,
    not_before: date | None = None,
    preferred_vendor: str | None = None,
    prefer_classroom: bool = True,
) -> VendorSearch:
    """
    Pick a vendor + batch with plain rules. Order of preference:
    client's preferred vendor, then classroom over online, then cheapest, then earliest.
    Every rejected option comes back with the reason, for the plan's explanation.
    """
    batches = list(batches)
    passing: list[VendorOption] = []
    rejected: list[str] = []

    for vendor in vendors:
        if vendor.skill != skill:
            continue
        rows = [b for b in batches if b.vendor_id == vendor.vendor_id and b.skill == skill]
        if not rows:
            rejected.append(f"{vendor.vendor_name}: no upcoming {skill.value} batch listed")
            continue
        for b in rows:
            label = f"{vendor.vendor_name} {b.batch_code}"
            if need_certification and not vendor.certification_offered:
                rejected.append(f"{label}: no certification offered")
            elif not _city_matches(vendor, city):
                rejected.append(f"{label}: classroom in {vendor.city}, work location is {city}")
            elif b.seats_left < headcount:
                rejected.append(f"{label}: only {b.seats_left} seats left for {headcount} trainees")
            elif not_before and b.start < not_before:
                rejected.append(f"{label}: starts {b.start}, already too early/started")
            elif interview_date and b.end >= interview_date:
                rejected.append(f"{label}: ends {b.end}, not before the interview on {interview_date}")
            else:
                why = (f"{label}: {_inr(vendor.fee_per_trainee_inr)}/trainee, "
                       f"{b.seats_left} seats, {vendor.mode}")
                passing.append(VendorOption(vendor=vendor, batch=b, why=why))

    def is_preferred(o: VendorOption) -> bool:
        return bool(preferred_vendor) and preferred_vendor.casefold() in o.vendor.vendor_name.casefold()

    def sort_key(o: VendorOption):
        classroom_rank = (0 if o.vendor.mode == "classroom" else 1) if prefer_classroom else 0
        return (0 if is_preferred(o) else 1, classroom_rank, o.vendor.fee_per_trainee_inr, o.batch.start)

    passing.sort(key=sort_key)
    if passing and is_preferred(passing[0]):
        passing[0].why += " (client's preferred vendor)"
    return VendorSearch(chosen=passing[0] if passing else None, rejected=rejected)


def assign_vendor(track: TrainingTrack, option: VendorOption) -> TrainingTrack:
    """Copy the chosen vendor/batch facts onto the track (facts come from the files)."""
    v, b = option.vendor, option.batch
    track.vendor_id, track.vendor_name = v.vendor_id, v.vendor_name
    track.batch_code, track.mode = b.batch_code, v.mode
    track.fee_per_trainee_inr = v.fee_per_trainee_inr
    track.certification_fee_inr = v.certification_fee_inr if track.certification_required else None
    track.start, track.end, track.test_day = b.start, b.end, b.test_day
    track.stages = track_stage_names(track.certification_required)
    track.rationale = (track.rationale + " | " if track.rationale else "") + option.why
    return track


# ---- individual rule-check tools -------------------------------------------
def _find_vendor(vendors: Iterable[Vendor], track: TrainingTrack) -> Vendor | None:
    for v in vendors:
        if v.vendor_id == track.vendor_id and v.skill == track.skill:
            return v
    return None


def _find_batch(batches: Iterable[Batch], track: TrainingTrack) -> Batch | None:
    for b in batches:
        if (b.vendor_id == track.vendor_id and b.skill == track.skill
                and (track.batch_code is None or b.batch_code == track.batch_code)):
            return b
    return None


def check_vendor_teaches_skill(vendors: Iterable[Vendor], track: TrainingTrack) -> CheckResult:
    if not track.vendor_id:
        return _fail("vendor_teaches_skill", f"{track.skill.value}: no vendor chosen", track.skill)
    if _find_vendor(vendors, track):
        return _ok("vendor_teaches_skill",
                   f"{track.vendor_name or track.vendor_id} teaches {track.skill.value}", track.skill)
    return _fail("vendor_teaches_skill",
                 f"{track.vendor_id} does not teach {track.skill.value}", track.skill)


def check_seats_enough(batches: Iterable[Batch], track: TrainingTrack, headcount: int) -> CheckResult:
    batch = _find_batch(batches, track)
    if batch is None:
        return _fail("seats_enough", f"{track.skill.value}: batch not found", track.skill)
    if batch.seats_left >= headcount:
        return _ok("seats_enough",
                   f"{batch.batch_code}: {batch.seats_left} seats left for {headcount} trainees",
                   track.skill)
    return _fail("seats_enough",
                 f"{batch.batch_code}: only {batch.seats_left} seats left, {headcount} needed",
                 track.skill)


def check_certification_available(vendors: Iterable[Vendor], track: TrainingTrack) -> CheckResult:
    if not track.certification_required:
        return _ok("certification_available", "certification not required", track.skill)
    vendor = _find_vendor(vendors, track)
    if vendor and vendor.certification_offered:
        return _ok("certification_available",
                   f"{vendor.vendor_name} offers certification ({_inr(vendor.certification_fee_inr or 0)} per exam)",
                   track.skill)
    return _fail("certification_available",
                 f"certification is required but {track.vendor_name or track.vendor_id} does not offer it",
                 track.skill)


def check_fits_timeline(batches: Iterable[Batch], track: TrainingTrack, key_dates: KeyDates) -> CheckResult:
    batch = _find_batch(batches, track)
    if batch is None:
        return _fail("fits_timeline", f"{track.skill.value}: batch not found", track.skill)
    if key_dates.interview_date is None:
        return _ok("fits_timeline", "no interview date in the brief, cannot check", track.skill,
                   severity=Severity.WARN)
    if batch.end < key_dates.interview_date:
        return _ok("fits_timeline",
                   f"{batch.batch_code} ends {batch.end}, before the interview on {key_dates.interview_date}",
                   track.skill)
    return _fail("fits_timeline",
                 f"{batch.batch_code} ends {batch.end}, which is not before the interview on {key_dates.interview_date}",
                 track.skill)


def check_payer_valid(
    track: TrainingTrack,
    consents: Iterable[PayerConsent] = (),
    trainee_ids: Iterable[str] = (),
) -> CheckResult:
    """Exactly one payer; trainee-pay needs fee <= Rs 3,000 AND written yes from every trainee."""
    skill = track.skill
    if track.payer is None:
        return _fail("payer_valid", f"{skill.value}: nobody is set to pay for this training", skill)

    if track.payer == Payer.TRAINEE:
        fee = track.fee_per_trainee_inr
        if fee is None:
            return _fail("payer_valid", f"{skill.value}: fee unknown, cannot check trainee-pay", skill)
        if fee > TRAINEE_MAX_FEE_INR:
            return _fail("payer_valid",
                         f"{skill.value}: fee {_inr(fee)} is above the {_inr(TRAINEE_MAX_FEE_INR)} "
                         f"limit, so it cannot be trainee-paid (payer rule 2)", skill)
        trainees = list(trainee_ids)
        if not trainees:
            return _fail("payer_valid", f"{skill.value}: no trainees listed to check consent for", skill)
        agreed = {
            c.trainee_id for c in consents
            if c.skill == skill and c.answer == ConsentAnswer.YES
            and (c.max_fee_inr is None or c.max_fee_inr >= fee)
        }
        missing = [t for t in trainees if t not in agreed]
        if missing:
            return _fail("payer_valid",
                         f"{skill.value}: only {len(trainees) - len(missing)} of {len(trainees)} trainees "
                         f"agreed in writing to pay up to {_inr(fee)}; missing: {', '.join(missing)}. "
                         f"A training has one payer, so trainee-pay cannot work for everyone (payer rules 1-2)",
                         skill)
        return _ok("payer_valid", f"{skill.value}: all {len(trainees)} trainees agreed in writing", skill)

    if skill == Skill.BUSINESS and track.payer != Payer.ABC:
        return _ok("payer_valid",
                   f"{skill.value}: paid by {track.payer.value}. ABC normally pays Business unless "
                   f"the client contract says otherwise (payer rule 3): confirm the contract",
                   skill, severity=Severity.WARN)
    return _ok("payer_valid", f"{skill.value}: paid by {track.payer.value}", skill)


def check_no_dead_ends(plan: PlanVersion) -> CheckResult:
    """A dead end = a required training that has no way forward (no vendor, batch, payer or stages)."""
    problems: list[str] = []
    for t in plan.tracks:
        if not t.required:
            continue
        if not t.vendor_id:
            problems.append(f"{t.skill.value}: no vendor")
        if not t.batch_code:
            problems.append(f"{t.skill.value}: no batch")
        if t.payer is None:
            problems.append(f"{t.skill.value}: no payer")
        if not t.stages:
            problems.append(f"{t.skill.value}: no stages")
        if t.certification_required and not t.certification_fee_inr:
            problems.append(f"{t.skill.value}: certification required but no exam fee/vendor support")
    if not any(t.required for t in plan.tracks):
        problems.append("plan has no required training")
    if problems:
        return _fail("no_dead_ends", "; ".join(problems))
    return _ok("no_dead_ends", "every required training has a vendor, batch, payer and stages")


# ---- money ------------------------------------------------------------------
class CostLine(BaseModel):
    skill: Skill
    item: str                    # "training fee" | "certification fee"
    payer: Payer | None
    unit_inr: int
    count: int
    total_inr: int
    note: str = ""


class CostSummary(BaseModel):
    lines: list[CostLine]
    by_payer: dict[Payer, int]
    unassigned_inr: int          # fees nobody is set to pay yet
    abc_total_inr: int
    needs_account_lead_approval: bool


def compute_costs(
    tracks: Iterable[TrainingTrack],
    headcount: int,
    certification_takers: int | None = None,
) -> CostSummary:
    """
    Vendors charge the full fee per trainee at enrolment and never refund (rule 6),
    so training fees use the full headcount. Certification fees are charged only
    for trainees who sit the exam; if that number is not known yet we show the
    maximum (headcount) and say so.
    """
    lines: list[CostLine] = []
    by_payer: dict[Payer, int] = {p: 0 for p in Payer}
    unassigned = 0

    for t in tracks:
        if not t.required or t.fee_per_trainee_inr is None:
            continue
        items = [CostLine(skill=t.skill, item="training fee", payer=t.payer,
                          unit_inr=t.fee_per_trainee_inr, count=headcount,
                          total_inr=t.fee_per_trainee_inr * headcount)]
        if t.certification_required and t.certification_fee_inr:
            takers = headcount if certification_takers is None else certification_takers
            note = ("up to this many: only trainees who sit the exam are charged"
                    if certification_takers is None else "trainees who sit the exam")
            items.append(CostLine(skill=t.skill, item="certification fee", payer=t.payer,
                                  unit_inr=t.certification_fee_inr, count=takers,
                                  total_inr=t.certification_fee_inr * takers, note=note))
        for line in items:
            lines.append(line)
            if line.payer is None:
                unassigned += line.total_inr
            else:
                by_payer[line.payer] += line.total_inr

    abc_total = by_payer[Payer.ABC]
    return CostSummary(lines=lines, by_payer=by_payer, unassigned_inr=unassigned,
                       abc_total_inr=abc_total,
                       needs_account_lead_approval=abc_total > ABC_SPEND_LIMIT_INR)


def run_plan_checks(
    plan: PlanVersion,
    vendors: Iterable[Vendor],
    batches: Iterable[Batch],
    consents: Iterable[PayerConsent] = (),
    trainee_ids: Iterable[str] = (),
) -> list[CheckResult]:
    vendors, batches, consents, trainee_ids = list(vendors), list(batches), list(consents), list(trainee_ids)
    results: list[CheckResult] = []
    if not plan.headcount:
        results.append(_fail("headcount_known", "headcount is missing from the plan"))
    for t in plan.tracks:
        if not t.required:
            continue
        results.append(check_vendor_teaches_skill(vendors, t))
        results.append(check_seats_enough(batches, t, plan.headcount or 0))
        results.append(check_certification_available(vendors, t))
        results.append(check_fits_timeline(batches, t, plan.key_dates))
        results.append(check_payer_valid(t, consents, trainee_ids))
    results.append(check_no_dead_ends(plan))
    return results


def finalize_plan(
    plan: PlanVersion,
    vendors: Iterable[Vendor],
    batches: Iterable[Batch],
    consents: Iterable[PayerConsent] = (),
    trainee_ids: Iterable[str] = (),
    certification_takers: int | None = None,
) -> CostSummary:
    """Run every check, compute the money, and write the results onto the plan."""
    checks = run_plan_checks(plan, vendors, batches, consents, trainee_ids)
    costs = compute_costs(plan.tracks, plan.headcount or 0, certification_takers)
    if costs.needs_account_lead_approval:
        checks.append(_fail(
            "abc_spend_limit",
            f"ABC would spend {_inr(costs.abc_total_inr)}, above {_inr(ABC_SPEND_LIMIT_INR)}: "
            f"the account lead must approve before this goes live",
            severity=Severity.WARN))
    else:
        checks.append(_ok("abc_spend_limit",
                          f"ABC spend {_inr(costs.abc_total_inr)} is within {_inr(ABC_SPEND_LIMIT_INR)}"))
    if costs.unassigned_inr:
        checks.append(_fail("money_clarity",
                            f"{_inr(costs.unassigned_inr)} of fees have no payer yet",
                            severity=Severity.WARN))
    plan.checks = checks
    plan.abc_spend_inr = costs.abc_total_inr
    plan.needs_account_lead_approval = costs.needs_account_lead_approval
    return costs


# ============================================================================
# B. TRAINEE RULES (attendance, results, drops, risks)
# ============================================================================
def meets_attendance(attended: int, held: int) -> bool:
    """>= 80%, using whole numbers so 4 of 5 is exactly 80% (no float rounding)."""
    return held > 0 and attended * 100 >= MIN_ATTENDANCE_PCT * held


class AttendanceStatus(StrEnum):
    ELIGIBLE = "eligible"
    NOT_ELIGIBLE = "not_eligible"
    NEEDS_REVIEW = "needs_review"     # vendor sheets conflict and the answer depends on it


class AttendanceCheck(BaseModel):
    status: AttendanceStatus
    attended: int
    held: int
    unresolved: int
    detail: str


def check_attendance(track: TrackState) -> AttendanceCheck:
    held, attended, unresolved = track.sessions_held, track.sessions_attended, track.unresolved_days
    if held == 0:
        return AttendanceCheck(status=AttendanceStatus.NOT_ELIGIBLE, attended=0, held=0,
                               unresolved=0, detail="no sessions recorded yet")
    pct = round(100 * attended / held, 1)
    base = f"{attended} of {held} sessions attended ({pct}%), minimum {MIN_ATTENDANCE_PCT}%"
    if meets_attendance(attended, held):
        extra = f"; {unresolved} conflicting day(s) do not change the result" if unresolved else ""
        return AttendanceCheck(status=AttendanceStatus.ELIGIBLE, attended=attended, held=held,
                               unresolved=unresolved, detail=base + extra)
    if meets_attendance(attended + unresolved, held):
        return AttendanceCheck(status=AttendanceStatus.NEEDS_REVIEW, attended=attended, held=held,
                               unresolved=unresolved,
                               detail=base + f"; {unresolved} conflicting day(s) decide the outcome")
    return AttendanceCheck(status=AttendanceStatus.NOT_ELIGIBLE, attended=attended, held=held,
                           unresolved=unresolved, detail=base)


def can_still_reach_attendance(track: TrackState, planned_sessions: int) -> bool:
    """Even if the trainee attends every remaining session, can they still reach 80%?"""
    held = track.sessions_held
    remaining = max(planned_sessions - held, 0)
    best = track.sessions_attended + track.unresolved_days + remaining
    return meets_attendance(best, max(planned_sessions, held))


class Outcome(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    ABSENT = "absent"


class ResultDecision(BaseModel):
    outcome: Outcome
    target: TrackStage | None        # None = do not move the track
    needs_human: bool
    reason: str
    retest_by: date | None = None


def retest_deadline(test_date: date) -> date:
    return test_date + timedelta(days=RETEST_WINDOW_DAYS)


def decide_result(
    track: TrackState,
    *,
    kind: str,                       # "test" | "retest"
    on: date,
    score: float | None = None,
    absent: bool = False,
    valid_reason: bool = False,
    certification_required: bool = False,
) -> ResultDecision:
    """
    Decide what a test/retest result means. Call it ONCE per new result event
    (the daily runner de-duplicates events first), because it counts earlier
    retests when deciding whether a retest is still allowed.
    """
    if score is None and not absent:
        raise ValueError("decide_result needs a score or absent=True")
    is_retest = kind == "retest"
    outcome = (Outcome.ABSENT if absent
               else Outcome.PASS if score >= PASS_MARK else Outcome.FAIL)

    att = check_attendance(track)
    if att.status == AttendanceStatus.NOT_ELIGIBLE:
        if absent:
            return ResultDecision(outcome=outcome, target=None, needs_human=False,
                                  reason=f"cannot sit the test: {att.detail}")
        return ResultDecision(outcome=outcome, target=None, needs_human=True,
                              reason=f"a score was recorded but attendance is too low: {att.detail}")
    if att.status == AttendanceStatus.NEEDS_REVIEW:
        return ResultDecision(outcome=outcome, target=None, needs_human=True,
                              reason=f"cannot decide until the attendance conflict is resolved: {att.detail}")

    if is_retest and track.retests_used >= MAX_RETESTS:
        return ResultDecision(outcome=outcome, target=None, needs_human=True,
                              reason="a second retest is not allowed (payer rule 7)")

    if absent:
        if not is_retest:
            if valid_reason:
                return ResultDecision(outcome=outcome, target=TrackStage.RETEST_DUE, needs_human=False,
                                      retest_by=retest_deadline(on),
                                      reason="missed the test with a valid reason: one free retest")
            return ResultDecision(outcome=outcome, target=None, needs_human=True,
                                  reason="missed the test and no valid reason on file: ask the trainee")
        extra = " (a reason was given)" if valid_reason else ""
        return ResultDecision(
            outcome=outcome, target=None, needs_human=True,
            reason=f"missed the retest{extra}. A second retest is not allowed (payer rule 7), "
                   f"so the coordinator/account lead must decide")

    if outcome == Outcome.PASS:
        return ResultDecision(outcome=outcome, target=after_test_pass_target(certification_required),
                              needs_human=False,
                              reason=f"scored {score:g}, pass mark is {PASS_MARK}")
    if not is_retest:
        return ResultDecision(outcome=outcome, target=TrackStage.RETEST_DUE, needs_human=False,
                              retest_by=retest_deadline(on),
                              reason=f"scored {score:g}, below {PASS_MARK}: one free retest within "
                                     f"{RETEST_WINDOW_DAYS} days")
    return ResultDecision(outcome=outcome, target=TrackStage.NOT_CLEARED, needs_human=True,
                          reason=f"failed the retest ({score:g}): proposed Not cleared, coordinator confirms")


class DropBasis(StrEnum):
    WRITTEN_NOTICE = "written_notice"
    NO_CONTACT = "no_contact"


class DropProposal(BaseModel):
    propose: bool
    basis: DropBasis | None
    reason: str
    needs_coordinator_confirmation: bool = True    # always: the coordinator confirms every drop


def evaluate_drop(state: TraineeState, *, written_notice: bool = False) -> DropProposal:
    """
    Handbook: Dropped only when (a) the trainee tells us in writing, or (b) 3 working
    days in a row with no contact after at least two nudges. Hearsay is never enough:
    the caller passes written_notice=True only for a CONFIRMED written message.
    We count working days of no contact from the first day without contact, and
    require that two nudges have been sent; the handbook is not explicit about whether
    the 3 days start before or after the nudges, so the reason says what was counted.
    """
    if state.stage == Stage.DROPPED:
        return DropProposal(propose=False, basis=None, reason="already dropped",
                            needs_coordinator_confirmation=False)
    if written_notice:
        return DropProposal(propose=True, basis=DropBasis.WRITTEN_NOTICE,
                            reason="the trainee told us in writing (handbook rule a)")
    days, nudges = state.consecutive_no_contact_days, state.nudges_sent
    if days >= NO_CONTACT_DAYS_FOR_DROP and nudges >= NUDGES_BEFORE_DROP:
        return DropProposal(
            propose=True, basis=DropBasis.NO_CONTACT,
            reason=f"{days} working days in a row with no contact and {nudges} nudges sent "
                   f"(handbook rule b; days counted from the first day without contact)")
    return DropProposal(
        propose=False, basis=None,
        reason=f"not enough for a drop: {days} of {NO_CONTACT_DAYS_FOR_DROP} no-contact days, "
               f"{nudges} of {NUDGES_BEFORE_DROP} nudges")


class RiskFinding(BaseModel):
    kind: AlertKind
    severity: Severity
    skill: Skill | None = None
    reason: str
    rule: str


def trailing_absences(track: TrackState) -> int:
    """How many most-recent days in a row the trainee was absent (a conflict breaks the run)."""
    run = 0
    for day in sorted(track.attendance_by_date, reverse=True):
        if track.attendance_by_date[day] is False:
            run += 1
        else:
            break
    return run


def detect_risks(
    state: TraineeState, planned_sessions: dict[Skill, int] | None = None
) -> list[RiskFinding]:
    """Stuck / at-risk rules. Plain thresholds, no model. Call after each day is applied."""
    if state.stage in (Stage.DROPPED, Stage.NOT_CLEARED):
        return []
    planned_sessions = planned_sessions or {}
    findings: list[RiskFinding] = []

    for skill, track in state.tracks.items():
        if track.stage in FINAL_TRACK_STAGES:
            continue

        run = trailing_absences(track)
        if run >= ABSENCE_STREAK_WARN:
            findings.append(RiskFinding(
                kind=AlertKind.ABSENCE_STREAK,
                severity=Severity.HIGH if run >= ABSENCE_STREAK_HIGH else Severity.WARN,
                skill=skill,
                reason=f"absent {run} days in a row in {skill.value}",
                rule=f"absences in a row >= {ABSENCE_STREAK_WARN} (warn), >= {ABSENCE_STREAK_HIGH} (high)"))

        planned = planned_sessions.get(skill)
        if planned and track.sessions_held and not can_still_reach_attendance(track, planned):
            findings.append(RiskFinding(
                kind=AlertKind.LOW_ATTENDANCE, severity=Severity.HIGH, skill=skill,
                reason=(f"{skill.value}: {track.sessions_attended} of {planned} planned sessions "
                        f"attended so far; even full attendance from now cannot reach "
                        f"{MIN_ATTENDANCE_PCT}%, so the test is out of reach"),
                rule=f"best possible attendance < {MIN_ATTENDANCE_PCT}% of planned sessions"))

        scored_fails = [a for a in track.attempts if a.score is not None and a.score < PASS_MARK]
        missed_retest = any(a.absent and a.kind.value == "retest" for a in track.attempts)
        missed_test = any(a.absent and a.kind.value == "test" for a in track.attempts)
        # Only alert while the problem is still open: a trainee who has since passed the
        # retest (stage moved on) must not keep getting "failed test" alerts every day.
        still_open = track.stage == TrackStage.RETEST_DUE
        if len(scored_fails) >= 2 or missed_retest:
            findings.append(RiskFinding(
                kind=AlertKind.RETEST_FAILED_OR_MISSED, severity=Severity.HIGH, skill=skill,
                reason=f"{skill.value}: retest failed or missed; no free retest is left",
                rule="a second retest is not allowed (payer rule 7)"))
        elif still_open and (scored_fails or missed_test):
            findings.append(RiskFinding(
                kind=AlertKind.TEST_FAILED, severity=Severity.WARN, skill=skill,
                reason=f"{skill.value}: test failed or missed; a free retest is available",
                rule=f"score < {PASS_MARK}, or absent"))

    if state.consecutive_no_contact_days >= NO_REPLY_DAYS_WARN:
        days = state.consecutive_no_contact_days
        findings.append(RiskFinding(
            kind=AlertKind.NO_REPLY,
            severity=Severity.HIGH if days >= NO_CONTACT_DAYS_FOR_DROP else Severity.WARN,
            reason=f"no contact for {days} working days ({state.nudges_sent} nudges sent)",
            rule=f"no reply >= {NO_REPLY_DAYS_WARN} working days (about 48 hours)"))
    return findings