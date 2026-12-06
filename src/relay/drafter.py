"""
drafter.py - Agent 3: alerts and review items in, message DRAFTS out.

Who decides what (the split is the point of the design):
  CODE   decides WHO gets a message, WHEN, and every fact in it: names, dates, counts, rupees.
         It builds a short list of facts for each message.
  MODEL  only writes the wording. It gets the facts and nothing else.
  CHECK  code rejects a wording that adds a number or date not in the facts, drops a
         required fact, contains an email/phone, or (to trainees) talks about dropping.
         A rejected wording is retried; if the model is down or keeps failing, a plain
         template is used instead (generated_by="template"), so a draft always exists.

Nothing here sends anything. Every draft starts as DRAFT: the coordinator approves
(handbook: "Coordinator approves every message before it goes").
The idempotency_key makes drafting the same day twice produce the same drafts.

What is deliberately NOT sent:
  * a nudge to someone whose drop is waiting for the coordinator's decision
  * unconfirmed drops in the client summary (handbook: coordinator confirms first)
"""
from __future__ import annotations

import hashlib
import re
from datetime import date

from pydantic import BaseModel, Field

from . import rules
from .llm import LLM, LLMOutputError, LLMUnavailable
from .models import (
    Alert, AlertKind, Audience, MessageDraft, MessageKind, MessageText, Payer, PlanVersion,
    ReviewItem, ReviewKind, ReviewStatus, Skill, Stage, Trainee, TraineeState, TrackStage, Vendor,
)
from .trace import Tracer, step

LLM_SCOPES = ("all", "summary", "none")
SENDER = "Neha Kapoor, ABC Corp"          # the coordinator named in the data pack

SYSTEM_WRITE = f"""You write ONE short, polite, plain-English message for a training coordinator.
You are given FACTS. Use only those facts.
Rules:
- Do not add any number, date, amount or name that is not in the facts.
- Do not promise anything and do not threaten. Do not mention anyone being dropped.
- Keep the body under 90 words. Start with a greeting and end with: {SENDER}
- Return a subject and a body."""


# ----------------------------------------------------------------------------
# small helpers (plain code)
# ----------------------------------------------------------------------------
def _d(d: date) -> str:
    return f"{d.day} {d:%b}"


def _first(name: str) -> str:
    return name.split()[0] if name.split() else name


def _digits(text: str) -> set[str]:
    return set(re.findall(r"\d+", text))


def draft_id(key: str) -> str:
    return "dr-" + hashlib.sha1(key.encode()).hexdigest()[:10]


def _inr(n: int) -> str:
    return f"Rs {n:,}"


class Facts(BaseModel):
    lines: list[str]                                          # what the message may say
    must_include: list[str] = Field(default_factory=list)     # words/dates that must appear
    audience: Audience = Audience.TRAINEE


def make_check(facts: Facts):
    allowed = _digits(" ".join(facts.lines)) | _digits(SENDER)

    def check(m: MessageText) -> list[str]:
        text = f"{m.subject}\n{m.body}"
        problems: list[str] = []
        extra = sorted(_digits(text) - allowed)
        if extra:
            problems.append(f"numbers not in the facts: {', '.join(extra)}")
        for needle in facts.must_include:
            if needle.casefold() not in text.casefold():
                problems.append(f"must mention '{needle}'")
        if "@" in text or re.search(r"(?<!\d)[6-9]\d{9}(?!\d)", text):
            problems.append("no email addresses or phone numbers")
        if facts.audience == Audience.TRAINEE and re.search(r"\bdrop", text, re.I):
            problems.append("do not mention dropping to a trainee")
        if not m.body.strip() or not m.subject.strip():
            problems.append("subject and body must not be empty")
        return problems

    return check


def _write(
    llm: LLM | None, facts: Facts, template: MessageText, *, tag: str, tracer_step=None,
) -> tuple[MessageText, str]:
    """Wording from the model if it passes the check, else the template. Returns (text, generated_by)."""
    if llm is not None:
        user = "FACTS:\n" + "\n".join(f"- {x}" for x in facts.lines)
        try:
            res = llm.structured(MessageText, system=SYSTEM_WRITE, user=user, tag=tag, check=make_check(facts))
            if tracer_step is not None:
                tracer_step.llm = f"{res.provider}:{res.model}"
                for n in res.notes:
                    tracer_step.note(f"{tag}: {n}")
            return res.output, "llm"
        except (LLMUnavailable, LLMOutputError) as e:
            if tracer_step is not None:
                tracer_step.note(f"{tag}: model failed, used template ({str(e)[:100]})")
    return template, "template"


def _draft(key: str, kind: MessageKind, audience: Audience, recipient: str, text: MessageText,
           by: str, day: int, alerts: list[str]) -> MessageDraft:
    return MessageDraft(
        draft_id=draft_id(key), idempotency_key=key, kind=kind, audience=audience, recipient_ref=recipient,
        subject=text.subject.strip(), body=text.body.strip(), based_on_alerts=sorted(alerts),
        generated_by=by, created_day=day)


def _alert_ids(alerts: list[Alert], tid: str, *kinds: AlertKind) -> list[str]:
    return [a.alert_id for a in alerts if a.trainee_id == tid and a.kind in kinds]


# ----------------------------------------------------------------------------
# 1. trainee nudges and retest notices
# ----------------------------------------------------------------------------
NUDGE_KINDS = (AlertKind.NO_REPLY, AlertKind.ABSENCE_STREAK)


def nudge_targets(alerts: list[Alert], states: dict[str, TraineeState]) -> list[str]:
    """Trainees who get a nudge today: quiet or absent, still active, and no drop waiting on Neha."""
    ids = sorted({a.trainee_id for a in alerts if a.trainee_id and a.kind in NUDGE_KINDS})
    return [t for t in ids if (s := states.get(t)) and s.stage not in (Stage.DROPPED, Stage.NOT_CLEARED)
            and not s.drop_proposed]


def draft_trainee_nudges(
    alerts: list[Alert], states: dict[str, TraineeState], roster: list[Trainee], day: int,
    *, llm: LLM | None = None, tracer: Tracer | None = None,
) -> list[MessageDraft]:
    names = {t.trainee_id: t.full_name for t in roster}
    out: list[MessageDraft] = []
    with step(tracer, "drafter.nudges", day=day, input=f"{len(alerts)} alerts") as s:
        for tid in nudge_targets(alerts, states):
            first = _first(names.get(tid, tid))
            st = states[tid]
            lines = [f"Trainee first name: {first}",
                     "We have not heard from them for a few days and they have missed recent sessions."
                     if st.consecutive_no_contact_days else "They have missed recent sessions.",
                     "Ask them to reply today and say whether they are still attending the training.",
                     "Offer help if something is stopping them."]
            facts = Facts(lines=lines, must_include=[first])
            tmpl = MessageText(
                subject="Checking in on your training",
                body=f"Hi {first},\n\nWe have not heard from you and you have missed some recent sessions. "
                     f"Please reply today and let us know if you are still attending. "
                     f"If something is in the way, tell us and we will help.\n\n{SENDER}")
            text, by = _write(llm, facts, tmpl, tag=f"nudge {tid}", tracer_step=s)
            out.append(_draft(f"nudge|{tid}|d{day}", MessageKind.TRAINEE_NUDGE, Audience.TRAINEE, tid, text, by, day,
                              _alert_ids(alerts, tid, *NUDGE_KINDS)))
        s.output = f"{len(out)} nudge drafts"
    return out


def retest_deadline_for(state: TraineeState, skill: Skill) -> date | None:
    track = state.tracks.get(skill)
    tests = [a for a in (track.attempts if track else []) if a.kind.value == "test"]
    return rules.retest_deadline(max(a.on for a in tests)) if tests else None


def draft_retest_notices(
    alerts: list[Alert], states: dict[str, TraineeState], roster: list[Trainee], day: int,
    *, llm: LLM | None = None, tracer: Tracer | None = None,
) -> list[MessageDraft]:
    """One notice per trainee per training whose track is waiting for the free retest."""
    names = {t.trainee_id: t.full_name for t in roster}
    out: list[MessageDraft] = []
    with step(tracer, "drafter.retests", day=day, input=f"day {day}") as s:
        for tid, st in sorted(states.items()):
            if st.stage in (Stage.DROPPED, Stage.NOT_CLEARED) or st.drop_proposed:
                continue
            for skill, track in st.tracks.items():
                if track.stage != TrackStage.RETEST_DUE or track.retests_used >= rules.MAX_RETESTS:
                    continue
                by_date = retest_deadline_for(st, skill)
                if by_date is None:
                    continue
                first = _first(names.get(tid, tid))
                lines = [f"Trainee first name: {first}", f"Training: {skill.value}",
                         f"They are entitled to one free retest, to be taken by {_d(by_date)}.",
                         "Ask them to confirm they will take it, and to say if they cannot."]
                facts = Facts(lines=lines, must_include=[first, skill.value, _d(by_date)])
                tmpl = MessageText(
                    subject=f"Your free {skill.value} retest",
                    body=f"Hi {first},\n\nYou can take one free {skill.value} retest, by {_d(by_date)}. "
                         f"Please confirm you will take it, or tell us if you cannot.\n\n{SENDER}")
                text, by = _write(llm, facts, tmpl, tag=f"retest {tid} {skill.value}", tracer_step=s)
                out.append(_draft(f"retest|{tid}|{skill.value}", MessageKind.TRAINEE_RETEST_NOTICE, Audience.TRAINEE,
                                  tid, text, by, day, _alert_ids(alerts, tid, AlertKind.TEST_FAILED)))
        s.output = f"{len(out)} retest drafts"
    return out


# ----------------------------------------------------------------------------
# 2. vendor escalations (something on the vendor's side blocks a trainee)
# ----------------------------------------------------------------------------
_DATE_IN_NAME = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def vendor_for_file(file: str, vendors: list[Vendor]) -> Vendor | None:
    low = file.casefold()
    for v in vendors:
        if v.vendor_name.split()[0].casefold() in low:
            return v
    return None


def _file_day(file: str) -> str:
    m = _DATE_IN_NAME.search(file)
    return _d(date(int(m[1]), int(m[2]), int(m[3]))) if m else "recent"


def draft_vendor_escalations(
    review_items: list[ReviewItem], vendors: list[Vendor], roster: list[Trainee], day: int,
    *, llm: LLM | None = None, tracer: Tracer | None = None,
) -> list[MessageDraft]:
    names = {t.trainee_id: t.full_name for t in roster}
    per_vendor: dict[str, list[str]] = {}
    for it in review_items:
        if it.status != ReviewStatus.OPEN or not it.evidence:
            continue
        file = it.evidence[0].file
        vendor = vendor_for_file(file, vendors)
        if vendor is None:
            continue
        when = _file_day(file)
        if it.kind == ReviewKind.DUPLICATE_ROW and it.trainee_id:
            per_vendor.setdefault(vendor.vendor_id, []).append(
                f"{names.get(it.trainee_id, it.trainee_id)} appears twice on your {when} sheet with different "
                f"answers (present and absent). Please confirm which is correct.")
        elif it.kind == ReviewKind.MISSING_FROM_SHEET:
            who = [names.get(t, t) for t in re.findall(r"\bT\d{2}\b", it.summary)]
            if who:
                per_vendor.setdefault(vendor.vendor_id, []).append(
                    f"{', '.join(who)} on our roster but not on your {when} sheet. "
                    f"Please confirm whether they are enrolled.")
    out: list[MessageDraft] = []
    with step(tracer, "drafter.vendors", day=day, input=f"{len(review_items)} review items") as s:
        by_id = {v.vendor_id: v for v in vendors}
        for vid, asks in sorted(per_vendor.items()):
            v = by_id[vid]
            asks = sorted(set(asks))
            facts = Facts(lines=[f"Vendor: {v.vendor_name}", "Things we need them to check:", *asks],
                          must_include=[v.vendor_name.split()[0]], audience=Audience.VENDOR)
            body = "\n".join(f"- {a}" for a in asks)
            tmpl = MessageText(subject="Please check your attendance sheet",
                               body=f"Hello {v.vendor_name} team,\n\nCould you please check the following:\n{body}\n\n"
                                    f"Thank you,\n{SENDER}")
            text, by = _write(llm, facts, tmpl, tag=f"vendor {vid}", tracer_step=s)
            out.append(_draft(f"vendor|{vid}|d{day}", MessageKind.VENDOR_ESCALATION, Audience.VENDOR, vid, text,
                              by, day, []))
        s.output = f"{len(out)} vendor drafts"
    return out


# ----------------------------------------------------------------------------
# 3. client daily summary (all numbers by code)
# ----------------------------------------------------------------------------
class StatusSnapshot(BaseModel):
    """Counts the client summary and the final report both use. Pure code."""
    day: int
    overall: dict[str, int]                         # overall stage -> trainees
    per_track: dict[str, dict[str, int]]            # skill -> track stage -> trainees
    stuck: int                                      # trainees with a HIGH alert today
    confirmed_dropped: int
    awaiting_decision: int                          # open review items
    plan_version: int
    cost_by_payer: dict[str, int]
    unassigned_inr: int
    abc_total_inr: int


def status_snapshot(
    states: dict[str, TraineeState], plan: PlanVersion, alerts: list[Alert], review_items: list[ReviewItem], day: int,
) -> StatusSnapshot:
    overall: dict[str, int] = {}
    per_track: dict[str, dict[str, int]] = {}
    for st in states.values():
        overall[st.stage.value] = overall.get(st.stage.value, 0) + 1
        for skill, tr in st.tracks.items():
            d = per_track.setdefault(skill.value, {})
            d[tr.stage.value] = d.get(tr.stage.value, 0) + 1
    costs = rules.compute_costs(plan.tracks, plan.headcount or len(states))
    stuck = {a.trainee_id for a in alerts if a.trainee_id and a.severity.value == "high"}
    return StatusSnapshot(
        day=day, overall=overall, per_track=per_track, stuck=len(stuck),
        confirmed_dropped=sum(1 for s in states.values() if s.stage == Stage.DROPPED),
        awaiting_decision=sum(1 for i in review_items if i.status == ReviewStatus.OPEN),
        plan_version=plan.version, cost_by_payer={p.value: costs.by_payer[p] for p in Payer},
        unassigned_inr=costs.unassigned_inr, abc_total_inr=costs.abc_total_inr)


def _summary_lines(snap: StatusSnapshot, on: date) -> list[str]:
    lines = [f"Date: {_d(on)}", f"Plan version in force: {snap.plan_version}"]
    for skill, stages in sorted(snap.per_track.items()):
        parts = ", ".join(f"{n} {st.replace('_', ' ')}" for st, n in sorted(stages.items()))
        lines.append(f"{skill} training: {parts}")
    lines.append(f"Trainees needing urgent follow-up by our team: {snap.stuck}")
    lines.append(f"Trainees confirmed as left the programme: {snap.confirmed_dropped}")
    pay = ", ".join(f"{k}: {_inr(v)}" for k, v in snap.cost_by_payer.items() if v)
    if pay:
        lines.append(f"Training fees by payer: {pay}")
    if snap.unassigned_inr:
        lines.append(f"Fees with no payer decided yet: {_inr(snap.unassigned_inr)}")
    return lines


def draft_client_summary(
    snap: StatusSnapshot, on: date, client_name: str, *, llm: LLM | None = None, tracer: Tracer | None = None,
) -> MessageDraft:
    lines = _summary_lines(snap, on)
    facts = Facts(lines=[f"Client: {client_name}", *lines], must_include=[_d(on)], audience=Audience.CLIENT)
    tmpl = MessageText(
        subject=f"Project status, {_d(on)}",
        body=f"Hello,\n\nStatus on {_d(on)}:\n" + "\n".join(f"- {x}" for x in lines[1:]) + f"\n\nRegards,\n{SENDER}")
    with step(tracer, "drafter.client_summary", day=snap.day, input=f"day {snap.day}") as s:
        text, by = _write(llm, facts, tmpl, tag="client summary", tracer_step=s)
        s.output = f"summary drafted by {by}"
    return _draft(f"summary|d{snap.day}|v{snap.plan_version}", MessageKind.CLIENT_DAILY_SUMMARY, Audience.CLIENT,
                  "client", text, by, snap.day, [])


def draft_client_questions(plan: PlanVersion, client_name: str, day: int = 0) -> MessageDraft | None:
    """The open questions of a plan as one email to the client. Template only: nothing to invent."""
    qs = [q for q in plan.open_questions]
    if not qs:
        return None
    body = "\n".join(f"{i}. {q.question} ({q.why_it_matters})" for i, q in enumerate(qs, 1))
    text = MessageText(subject=f"Questions on your training plan ({plan.project_code})",
                       body=f"Hello,\n\nTo finalise the plan we need your help with:\n{body}\n\nThank you,\n{SENDER}")
    return _draft(f"questions|{plan.project_code}|v{plan.version}", MessageKind.CLIENT_QUESTIONS, Audience.CLIENT,
                  "client", text, "template", day, [])


# ----------------------------------------------------------------------------
# the whole day
# ----------------------------------------------------------------------------
def draft_day_messages(
    *, day: int, on: date, alerts: list[Alert], review_items: list[ReviewItem], states: dict[str, TraineeState],
    plan: PlanVersion, roster: list[Trainee], vendors: list[Vendor], client_name: str,
    llm: LLM | None = None, tracer: Tracer | None = None, llm_scope: str = "all",
) -> list[MessageDraft]:
    """All drafts for one day. Same inputs -> same draft ids and keys, so the DB ignores repeats.

    llm_scope says which messages the model may word: "all", "summary" (only the client's daily summary,
    one call a day: kind to free-tier rate limits) or "none" (templates only)."""
    if llm_scope not in LLM_SCOPES:
        raise ValueError(f"llm_scope must be one of {LLM_SCOPES}")
    snap = status_snapshot(states, plan, alerts, review_items, day)
    many = llm if llm_scope == "all" else None
    one = llm if llm_scope in ("all", "summary") else None
    return (draft_trainee_nudges(alerts, states, roster, day, llm=many, tracer=tracer)
            + draft_retest_notices(alerts, states, roster, day, llm=many, tracer=tracer)
            + draft_vendor_escalations(review_items, vendors, roster, day, llm=many, tracer=tracer)
            + [draft_client_summary(snap, on, client_name, llm=one, tracer=tracer)])