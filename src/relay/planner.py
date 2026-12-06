"""
planner.py - Agent 1: a client's email in, a checked plan out.

Who decides what (this split is the point of the design):
  MODEL  reads the email and fills a small PlanDraft: which trainings, who the email says
         pays, the dates and place it states, and what it is silent about. Every value must
         come with an exact quote, and code checks that the quote is really in the email.
  CODE   does everything that has a right answer: picks the vendor and batch, looks up
         fees, applies the payer rules, checks seats/timeline/certification, adds up the
         money, and decides whether the plan can go to a human for approval.

If the model is down or keeps giving bad output, the planner does not crash and does not
guess: it returns an empty draft plus a review item, so a person writes the plan.
Plans are never edited once live: a change request makes a new version (revise_plan).
"""
from __future__ import annotations

import hashlib
import re
from datetime import date, datetime, timezone

from pydantic import BaseModel, Field

from . import rules
from .llm import LLM, UNTRUSTED_RULE, LLMOutputError, LLMUnavailable, wrap_source
from .models import (
    Batch, KeyDates, OpenQuestion, PayerConsent, Payer, PlanDraft, PlanStatus, PlanVersion, ReviewItem,
    ReviewKind, Skill, Source, TrainingTrack, Vendor,
)
from .trace import Tracer, step

SYSTEM_PLAN = f"""You read an email from a client of a training company and fill in a plan draft.
{UNTRUSTED_RULE}

Rules:
- Use ONLY what the email says. If it is silent, use null (or false for certification_required)
  and add a question to open_questions. Never guess a payer, a date, a place or a vendor.
- tracks: one per training the email asks for. Skills are exactly: Computer (computers, Excel, SQL),
  Business (communication, email, customers, phone), Logic (aptitude, problem solving).
  Do not add a training the email says is not needed.
- evidence_quote: a short quote copied exactly from the email that shows why the training is needed.
- payer_hint: 'ABC' if the email says ABC pays ('as usual' counts), 'client' if the sender's own
  company pays, 'trainee' if the trainees pay. Otherwise null. Whenever you set payer_hint, copy the
  exact words that say so into payer_quote. 'Cost we can discuss' is NOT a payer: use null.
- certification_required: true only if the email clearly says that training must be certified.
  If it only says 'some may need it', use false and ask who needs it.
- vendor_preference: a vendor the email asks for by name, else null. Do not suggest vendors.
- key_dates: ISO dates (YYYY-MM-DD). Take the year from the email's Date line. Use null for anything
  vague such as 'early Jan'.
- work_mode: 'on-site' or 'off-site' only if the email says so. work_location: the place named.
- headcount: the number the email gives, else null.
- open_questions: each thing a coordinator must ask the client before the plan can go live, and any
  direct question the sender asked us. Give a short reason in why_it_matters.
- Do not mention fees or vendors you were not told about."""

SYSTEM_CHANGE = f"""A client is asking to CHANGE an existing training plan. {UNTRUSTED_RULE}
The plan already has these trainings: {{existing}}.
Fill the draft with ONLY the trainings the email ADDS (skills not already in the plan).
Same rules as before: use only what the email says, copy exact quotes into evidence_quote and
(when you set payer_hint) payer_quote, use null when the email is silent. Leave key_dates empty
unless the email gives a new date. Put anything unclear in open_questions."""


# ----------------------------------------------------------------------------
# the content check: the model must prove its answers from the email
# ----------------------------------------------------------------------------
def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def make_check(text: str):
    t, low = _norm(text), text.lower()

    def check(d: PlanDraft) -> list[str]:
        problems: list[str] = []
        seen: set[Skill] = set()
        for tr in d.tracks:
            name = tr.skill.value
            if tr.skill in seen:
                problems.append(f"{name} is listed twice")
            seen.add(tr.skill)
            if not tr.evidence_quote or _norm(tr.evidence_quote) not in t:
                problems.append(f"{name}: evidence_quote must be copied exactly from the email")
            if tr.payer_hint is not None and (not tr.payer_quote or _norm(tr.payer_quote) not in t):
                problems.append(f"{name}: payer_hint needs a payer_quote copied exactly from the email "
                                f"(use null if the email does not say who pays)")
            if tr.certification_required and "certif" not in low:
                problems.append(f"{name}: certification_required is true but the email never mentions certification")
            if tr.vendor_preference and tr.vendor_preference.lower() not in low:
                problems.append(f"{name}: vendor '{tr.vendor_preference}' is not named in the email")
        if d.headcount is not None and not re.search(rf"\b{d.headcount}\b", text):
            problems.append(f"headcount {d.headcount} does not appear in the email")
        if d.work_location and _norm(d.work_location.split(",")[0]) not in t:
            problems.append(f"work_location '{d.work_location}' is not named in the email")
        for label, v in (("training_start", d.key_dates.training_start), ("interview_date", d.key_dates.interview_date),
                         ("offers_by", d.key_dates.offers_by), ("joining_date", d.key_dates.joining_date)):
            if v and (not re.search(rf"\b{v.day}\b", text) or v.strftime("%b").lower() not in low):
                problems.append(f"{label} {v} is not stated in the email: use null for dates it does not give")
        return problems

    return check


# ----------------------------------------------------------------------------
# result type
# ----------------------------------------------------------------------------
class PlanResult(BaseModel):
    plan: PlanVersion
    costs: rules.CostSummary | None = None
    review_items: list[ReviewItem] = Field(default_factory=list)
    used_model: bool = True
    llm: str = ""
    attempts: int = 0
    notes: list[str] = Field(default_factory=list)


def _status(plan: PlanVersion) -> PlanStatus:
    """Ready for a human to approve = nothing blocking and nothing left to ask the client.
    (Going over the ABC spend limit only adds a second approver; it does not block.)"""
    blocking = [c for c in plan.checks if not c.passed and c.check != "abc_spend_limit"]
    return PlanStatus.AWAITING_APPROVAL if not blocking and not plan.open_questions else PlanStatus.DRAFT


def _add_question(plan: PlanVersion, question: str, why: str) -> None:
    if not any(q.question.lower() == question.lower() for q in plan.open_questions):
        plan.open_questions.append(OpenQuestion(question=question, why_it_matters=why))


def _vendor_for(track: TrainingTrack, plan: PlanVersion, vendors, batches, *, preferred: str | None,
                headcount: int, not_before: date | None) -> None:
    search = rules.find_vendor_option(
        vendors, batches, skill=track.skill, headcount=headcount, city=plan.work_location,
        need_certification=track.certification_required, interview_date=plan.key_dates.interview_date,
        not_before=not_before, preferred_vendor=preferred)
    if search.chosen:
        rules.assign_vendor(track, search.chosen)
        if search.rejected:
            track.rationale += " | not chosen: " + "; ".join(search.rejected[:4])
        if preferred and preferred.casefold() not in search.chosen.vendor.vendor_name.casefold():
            why = next((r for r in search.rejected if preferred.casefold() in r.casefold()), "it did not fit")
            _add_question(plan, f"The client asked for {preferred} for {track.skill.value}, but "
                                f"{search.chosen.vendor.vendor_name} was chosen ({why}). Is that acceptable?",
                          "A named vendor could not be used")
    else:
        track.stages = rules.track_stage_names(track.certification_required)
        _add_question(plan, f"No vendor can teach {track.skill.value} for this brief. Options tried: "
                            f"{'; '.join(search.rejected[:4]) or 'none listed'}. What should we do?",
                      "A training with no vendor is a dead end")


def _refresh(plan: PlanVersion, vendors, batches, consents, trainee_ids) -> rules.CostSummary:
    costs = rules.finalize_plan(plan, vendors, batches, consents, trainee_ids)
    plan.status = _status(plan)
    return costs


def _fallback(project_code: str, version: int, source_name: str, why: str, notes: list[str],
              vendors, batches, now: datetime, label: str) -> PlanResult:
    plan = PlanVersion(project_code=project_code, version=version, created_at=now,
                       created_by="code (model unavailable)", headcount=None)
    _add_question(plan, "The language model could not draft this plan, so nothing was guessed. "
                        "Retry once the model is back, or write the plan by hand from the email.",
                  "No plan exists yet")
    costs = _refresh(plan, vendors, batches, (), ())
    rid = "rv-" + hashlib.sha1(f"plan-llm-failure|{project_code}|{version}|{source_name}".encode()).hexdigest()[:10]
    item = ReviewItem(item_id=rid, kind=ReviewKind.LLM_FAILURE, day=None,
                      summary=f"Planner could not read {source_name}: {why}",
                      evidence=[Source(file=source_name)])
    return PlanResult(plan=plan, costs=costs, review_items=[item], used_model=False, llm=label, notes=notes)


# ----------------------------------------------------------------------------
# 1. brief -> plan v1
# ----------------------------------------------------------------------------
def draft_plan(
    brief_text: str,
    *,
    source_name: str,
    project_code: str,
    llm: LLM,
    vendors: list[Vendor],
    batches: list[Batch],
    consents: list[PayerConsent] = (),        # type: ignore[assignment]
    trainee_ids: list[str] = (),              # type: ignore[assignment]
    tracer: Tracer | None = None,
    now: datetime | None = None,
    version: int = 1,
) -> PlanResult:
    now = now or datetime.now(timezone.utc)
    with step(tracer, "planner", day=None, input=f"{source_name} ({len(brief_text)} chars)") as s:
        try:
            res = llm.structured(PlanDraft, system=SYSTEM_PLAN, user=wrap_source(source_name, brief_text),
                                 tag=source_name, check=make_check(brief_text))
        except (LLMUnavailable, LLMOutputError) as e:
            notes = list(getattr(e, "notes", [])) or [str(e)]
            s.fail(f"model failed: {e}")
            s.llm = llm.label
            out = _fallback(project_code, version, source_name, str(e), notes, vendors, batches, now, llm.label)
            s.output = "no plan drafted: sent to the human review queue"
            return out

        d: PlanDraft = res.output
        s.llm = f"{res.provider}:{res.model}"
        for n in res.notes:
            s.note(n)

        plan = PlanVersion(project_code=project_code, version=version, created_at=now,
                           work_mode=d.work_mode, work_location=d.work_location, headcount=d.headcount,
                           key_dates=d.key_dates)
        headcount = d.headcount or 0
        for dt in d.tracks:
            track = TrainingTrack(
                skill=dt.skill, payer=rules.default_payer_for(dt.skill, dt.payer_hint),
                certification_required=dt.certification_required, rationale=dt.rationale,
                source=Source(file=source_name, quote=dt.evidence_quote))
            _vendor_for(track, plan, vendors, batches, preferred=dt.vendor_preference,
                        headcount=headcount, not_before=d.key_dates.training_start)
            plan.tracks.append(track)
            if track.payer is None:
                _add_question(plan, f"Who pays for {dt.skill.value} training: ABC, the client, or the trainees?",
                              "Every training needs exactly one payer before money can be committed")

        for q in d.open_questions:
            _add_question(plan, q.question, q.why_it_matters)
        if plan.work_mode is None:
            _add_question(plan, "Is the work on-site or off-site?", "It decides where trainees will work")
        if plan.key_dates.training_start is None:
            _add_question(plan, "What is the exact training start date?", "Vendor batches are chosen by date")
        if plan.key_dates.interview_date is None:
            _add_question(plan, "What is the interview date?", "Trainings must finish before the interview")
        if d.headcount is None:
            _add_question(plan, "How many trainees are needed?", "Seats and fees depend on the headcount")
        elif re.search(r"\b(around|about|approx\w*|roughly|nearly)\s+" + str(d.headcount) + r"\b", brief_text, re.I):
            _add_question(plan, f"The email says about {d.headcount} trainees. What is the exact number?",
                          "Seats and fees are counted per trainee")

        costs = _refresh(plan, vendors, batches, consents, trainee_ids)
        failed = [c for c in plan.checks if not c.passed]
        for c in failed[:6]:
            s.fail(f"{c.check}: {c.message}")
        s.output = (f"plan v{plan.version}: {len(plan.tracks)} trainings, {len(plan.open_questions)} questions, "
                    f"status {plan.status.value}")
        return PlanResult(plan=plan, costs=costs, used_model=True, llm=s.llm, attempts=res.attempts, notes=res.notes)


# ----------------------------------------------------------------------------
# 2. change request -> next plan version (the live plan is never edited)
# ----------------------------------------------------------------------------
def revise_plan(
    base: PlanVersion,
    change_text: str,
    *,
    source_name: str,
    llm: LLM,
    vendors: list[Vendor],
    batches: list[Batch],
    on: date,
    headcount: int | None = None,
    consents: list[PayerConsent] = (),        # type: ignore[assignment]
    trainee_ids: list[str] = (),              # type: ignore[assignment]
    tracer: Tracer | None = None,
    now: datetime | None = None,
    day: int | None = None,
) -> PlanResult:
    now = now or datetime.now(timezone.utc)
    version = base.version + 1
    with step(tracer, "planner", day=day, input=f"change to v{base.version}: {source_name}") as s:
        existing = ", ".join(t.skill.value for t in base.tracks) or "none"
        try:
            res = llm.structured(PlanDraft, system=SYSTEM_CHANGE.format(existing=existing),
                                 user=wrap_source(source_name, change_text), tag=source_name,
                                 check=make_check(change_text))
        except (LLMUnavailable, LLMOutputError) as e:
            s.fail(f"model failed: {e}")
            s.llm = llm.label
            s.output = "no new version drafted: sent to the human review queue"
            rid = "rv-" + hashlib.sha1(f"plan-change-llm-failure|{base.project_code}|{version}|{source_name}".encode()).hexdigest()[:10]
            item = ReviewItem(item_id=rid, kind=ReviewKind.LLM_FAILURE, day=day,
                              summary=f"Could not read the change request {source_name}: {e}",
                              evidence=[Source(file=source_name)])
            return PlanResult(plan=base, costs=None, review_items=[item], used_model=False, llm=llm.label,
                              notes=list(getattr(e, "notes", [])) or [str(e)])

        d: PlanDraft = res.output
        s.llm = f"{res.provider}:{res.model}"
        for n in res.notes:
            s.note(n)

        plan = base.model_copy(deep=True)
        plan.version, plan.status, plan.supersedes = version, PlanStatus.DRAFT, base.version
        plan.created_at, plan.created_by = now, "llm+code"
        plan.headcount = headcount or base.headcount
        plan.open_questions, plan.checks = [], []
        plan.change_reason = (d.tracks[0].evidence_quote if d.tracks and d.tracks[0].evidence_quote
                              else change_text.strip().splitlines()[-1][:200])

        have = {t.skill for t in plan.tracks}
        for dt in d.tracks:
            if dt.skill in have:
                _add_question(plan, f"The email mentions {dt.skill.value}, which is already in the plan. "
                                    f"Does it change anything? Changing an existing training is not automatic.",
                              "Only new trainings are added automatically")
                continue
            track = TrainingTrack(
                skill=dt.skill, payer=rules.default_payer_for(dt.skill, dt.payer_hint),
                certification_required=dt.certification_required, rationale=dt.rationale,
                source=Source(file=source_name, quote=dt.evidence_quote))
            _vendor_for(track, plan, vendors, batches, preferred=dt.vendor_preference,
                        headcount=plan.headcount or 0, not_before=on)
            plan.tracks.append(track)
            if track.payer is None:
                _add_question(plan, f"Who pays for {dt.skill.value} training: ABC, the client, or the trainees?",
                              "Every training needs exactly one payer")
        for q in d.open_questions:
            _add_question(plan, q.question, q.why_it_matters)

        costs = _refresh(plan, vendors, batches, consents, trainee_ids)
        for c in [c for c in plan.checks if not c.passed][:6]:
            s.fail(f"{c.check}: {c.message}")
        s.output = (f"plan v{plan.version} (change to v{base.version}): "
                    f"{len(plan.tracks)} trainings, status {plan.status.value}")
        return PlanResult(plan=plan, costs=costs, used_model=True, llm=s.llm, attempts=res.attempts, notes=res.notes)


# ----------------------------------------------------------------------------
# 3. re-check or decide a payer on a DRAFT plan (e.g. after the trainees reply)
# ----------------------------------------------------------------------------
def recheck_plan(plan: PlanVersion, vendors, batches, consents=(), trainee_ids=()) -> tuple[PlanVersion, rules.CostSummary]:
    """Re-run every check on a draft with the latest consents. A live plan is never changed."""
    if plan.status == PlanStatus.LIVE:
        raise ValueError("a live plan is never edited: make a new version instead")
    p = plan.model_copy(deep=True)
    return p, _refresh(p, vendors, batches, consents, trainee_ids)


def set_payer(plan: PlanVersion, skill: Skill, payer: Payer, vendors, batches, consents=(), trainee_ids=()
              ) -> tuple[PlanVersion, rules.CostSummary]:
    """A human decides who pays for one training on a DRAFT plan; everything is re-checked."""
    if plan.status == PlanStatus.LIVE:
        raise ValueError("a live plan is never edited: make a new version instead")
    p = plan.model_copy(deep=True)
    track = next((t for t in p.tracks if t.skill == skill), None)
    if track is None:
        raise KeyError(f"{skill.value} is not in plan v{p.version}")
    track.payer = payer
    p.open_questions = [q for q in p.open_questions if f"pays for {skill.value}" not in q.question]
    return p, _refresh(p, vendors, batches, consents, trainee_ids)