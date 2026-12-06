"""
report.py - the simple status at the end (deliverable 8), built only from what is in the database.

  * trainees per stage (overall, and per training)
  * who is stuck and why (the latest day's alerts, each with the rule that fired, plus pending drops)
  * cost by payer (for the live plan, and for a proposed plan that is not live yet)
  * what is waiting for a human (plans, messages, review items)

No model is used here. Every number is counted from the stored state, so the report can be
re-run at any moment and always agrees with the tracker.
"""
from __future__ import annotations

from collections import defaultdict

from pydantic import BaseModel, Field

from . import rules
from .db import Store
from .models import (
    AlertKind, MessageStatus, Payer, PlanStatus, PlanVersion, ReviewStatus, Severity, Skill, Stage, Trainee,
    TrackStage,
)

STAGE_ORDER = [s.value for s in Stage]
TRACK_ORDER = [s.value for s in TrackStage]
_PASSED = {TrackStage.CERT_PENDING, TrackStage.CERTIFIED}


class StuckTrainee(BaseModel):
    trainee_id: str
    name: str
    stage: str
    severity: str
    reasons: list[str]            # each: "what happened (rule: the threshold)"
    waiting_on_coordinator: str | None = None


class CostBlock(BaseModel):
    plan_version: int
    status: str
    by_payer: dict[str, int]
    unassigned_inr: int
    abc_total_inr: int
    over_abc_limit: bool
    lines: list[str]
    note: str = ""


class WeeklyStatus(BaseModel):
    project_code: str
    days_done: list[int]
    live_plan_version: int | None
    pending_plan_version: int | None = None
    pending_plan_note: str = ""
    headcount: int
    per_stage: dict[str, int]
    per_track: dict[str, dict[str, int]]
    stuck: list[StuckTrainee]
    cost_live: CostBlock | None = None
    cost_pending: CostBlock | None = None
    waiting: dict[str, int] = Field(default_factory=dict)


def _cost_block(plan: PlanVersion, headcount: int, takers: int | None, note: str = "") -> CostBlock:
    c = rules.compute_costs(plan.tracks, headcount, takers)
    return CostBlock(
        plan_version=plan.version, status=plan.status.value, by_payer={p.value: c.by_payer[p] for p in Payer},
        unassigned_inr=c.unassigned_inr, abc_total_inr=c.abc_total_inr, over_abc_limit=c.needs_account_lead_approval,
        lines=[f"{ln.skill.value} {ln.item}: {ln.count} x {rules._inr(ln.unit_inr)} = {rules._inr(ln.total_inr)}, "
               f"payer {ln.payer.value if ln.payer else 'NOT DECIDED'}" + (f" ({ln.note})" if ln.note else "")
               for ln in c.lines], note=note)


def build_status(store: Store, roster: list[Trainee], project_code: str = "NL-01") -> WeeklyStatus:
    names = {t.trainee_id: t.full_name for t in roster}
    states = {s.trainee_id: s for s in store.all_trainees()}
    live = store.live_plan(project_code)
    versions = store.plan_versions(project_code)
    pending = next((v for v in reversed(versions)
                    if live and v.version > live.version and v.status in (PlanStatus.DRAFT, PlanStatus.AWAITING_APPROVAL)),
                   None)
    days = store.days_done()

    per_stage: dict[str, int] = {s: 0 for s in STAGE_ORDER}
    per_track: dict[str, dict[str, int]] = defaultdict(lambda: {s: 0 for s in TRACK_ORDER})
    for st in states.values():
        per_stage[st.stage.value] += 1
        for skill, tr in st.tracks.items():
            per_track[skill.value][tr.stage.value] += 1

    # who is stuck: the latest day's alerts (older ones may already be solved), worst first
    last = max(days) if days else None
    reasons: dict[str, list[tuple[Severity, str]]] = defaultdict(list)
    for a in (store.alerts(day=last) if last else []):
        if a.trainee_id and a.kind not in (AlertKind.PLAN_IMPACT, AlertKind.SPEND_LIMIT):
            reasons[a.trainee_id].append((a.severity, f"{a.reason} (rule: {a.rule})"))
    rank = {Severity.HIGH: 0, Severity.WARN: 1, Severity.INFO: 2}
    stuck: list[StuckTrainee] = []
    for tid, rs in reasons.items():
        st = states.get(tid)
        if st is None or st.stage in (Stage.DROPPED, Stage.NOT_CLEARED):
            continue
        rs.sort(key=lambda x: rank[x[0]])
        stuck.append(StuckTrainee(
            trainee_id=tid, name=names.get(tid, tid), stage=st.stage.value, severity=rs[0][0].value,
            reasons=[r for _, r in rs],
            waiting_on_coordinator=(f"drop proposed: {st.drop_reason}" if st.drop_proposed else None)))
    # a trainee with a pending drop but no alert today is still worth a line
    for tid, st in states.items():
        if st.drop_proposed and tid not in reasons and st.stage not in (Stage.DROPPED, Stage.NOT_CLEARED):
            stuck.append(StuckTrainee(trainee_id=tid, name=names.get(tid, tid), stage=st.stage.value, severity="warn",
                                      reasons=[], waiting_on_coordinator=f"drop proposed: {st.drop_reason}"))
    stuck.sort(key=lambda x: (rank[Severity(x.severity)], x.trainee_id))

    headcount = (live.headcount if live and live.headcount else len(states))
    cost_live = cost_pending = None
    takers = None
    if live:
        cert = next((t.skill for t in live.tracks if t.required and t.certification_required), None)
        note = "certification fees are charged only for trainees who sit the exam"
        if cert:
            takers = sum(1 for s in states.values() if s.tracks.get(cert) and s.tracks[cert].stage in _PASSED)
            note += f"; counted for the {takers} trainees who have passed the {cert.value} test so far"
        cost_live = _cost_block(live, headcount, takers, note)
    if pending:
        why = [c.message for c in pending.checks if not c.passed and c.check not in ("abc_spend_limit",)]
        cost_pending = _cost_block(pending, pending.headcount or headcount, takers if live else None, "proposed, not live")
        pend_note = (f"plan v{pending.version} is waiting ({pending.status.value})"
                     + (": " + "; ".join(why[:3]) if why else "")
                     + (" | questions: " + " | ".join(q.question for q in pending.open_questions[:3])
                        if pending.open_questions else ""))
    else:
        pend_note = ""

    return WeeklyStatus(
        project_code=project_code, days_done=days, live_plan_version=live.version if live else None,
        pending_plan_version=pending.version if pending else None, pending_plan_note=pend_note, headcount=headcount,
        per_stage=per_stage, per_track={k: dict(v) for k, v in per_track.items()}, stuck=stuck,
        cost_live=cost_live, cost_pending=cost_pending,
        waiting={
            "messages awaiting approval": len(store.drafts(status=MessageStatus.DRAFT)),
            "approved messages not sent": len(store.drafts(status=MessageStatus.APPROVED)),
            "open review items": len(store.review_items(status=ReviewStatus.OPEN)),
            "drops waiting for the coordinator": sum(1 for s in states.values() if s.drop_proposed),
            "plans waiting": 1 if pending else 0,
        })


# ----------------------------------------------------------------------------
# text for the console, the README and the demo
# ----------------------------------------------------------------------------
def _table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _cost_md(c: CostBlock, title: str) -> str:
    rows = [[p, rules._inr(v)] for p, v in c.by_payer.items()]
    rows.append(["Not decided yet", rules._inr(c.unassigned_inr)])
    out = [f"### {title} (plan v{c.plan_version}, {c.status})", _table(["Payer", "Amount"], rows), ""]
    out += [f"- {x}" for x in c.lines]
    if c.over_abc_limit:
        out.append(f"- ABC spend {rules._inr(c.abc_total_inr)} is above {rules._inr(rules.ABC_SPEND_LIMIT_INR)}: "
                   f"the account lead must approve")
    if c.note:
        out.append(f"- Note: {c.note}")
    return "\n".join(out)


def to_markdown(s: WeeklyStatus) -> str:
    out = [f"# Project {s.project_code}: status after day {max(s.days_done) if s.days_done else 0}", "",
           f"Days run: {', '.join(map(str, s.days_done)) or 'none'} | live plan: v{s.live_plan_version} | "
           f"trainees: {sum(s.per_stage.values())}", "", "## Trainees per stage",
           _table(["Stage", "Trainees"], [[k, str(v)] for k, v in s.per_stage.items() if v])]
    out += ["", "## Per training"]
    for skill, d in sorted(s.per_track.items()):
        out.append(f"- **{skill}**: " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in d.items() if v))
    out += ["", f"## Who is stuck and why ({len(s.stuck)})"]
    if not s.stuck:
        out.append("Nobody.")
    for t in s.stuck:
        out.append(f"- **{t.name}** ({t.trainee_id}, {t.stage}, {t.severity})")
        out += [f"  - {r}" for r in t.reasons]
        if t.waiting_on_coordinator:
            out.append(f"  - WAITING ON COORDINATOR: {t.waiting_on_coordinator}")
    out += ["", "## Who pays for what"]
    if s.cost_live:
        out.append(_cost_md(s.cost_live, "Live plan"))
    if s.cost_pending:
        out += ["", _cost_md(s.cost_pending, "Proposed change, not live")]
    if s.pending_plan_note:
        out += ["", f"**Plan change:** {s.pending_plan_note}"]
    out += ["", "## Waiting for a person"] + [f"- {k}: {v}" for k, v in s.waiting.items()]
    return "\n".join(out) + "\n"