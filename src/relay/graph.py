"""
graph.py - the orchestrator: one project, one day at a time, humans in the loop.

Two lanes (the same two the assessment describes):

  PLAN LANE   start_project()   brief -> plan v1 (planner agent + rule checks)
              approve_plan()    a human approves (account lead if ABC spend > Rs 60,000) -> plan goes live
              decide_payer()    a human settles "who pays" on a draft plan, everything is re-checked

  DAY LANE    run_day(n)        a LangGraph of small nodes:
                  ingest -> read -> [plan_change] -> apply -> draft -> persist
              Only `persist` writes to the database, in ONE transaction, so a day is all-or-nothing.
              Running a day that is already done changes nothing.

  HUMAN STEPS approve_draft / reject_draft / send_draft   every message
              confirm_drop / decline_drop                 every drop (handbook: coordinator confirms)
              activate_plan()                             a new plan version goes live and the
                                                          trainee stages are re-derived

What the graph never does: send anything, drop anyone, or make a plan live by itself.

Which plan does the daily runner use? The LIVE one. On day 3 the client asks for Logic: that makes a
PROPOSED plan v2 plus an impact report. Until a human approves v2, the live plan v1 keeps running.
Approving v2 (activate_plan) is what moves trainees back to "In training" where Logic is now required.
"""
from __future__ import annotations

import hashlib
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from . import drafter, planner, rules
from .db import Store
from .ingest import DayInput, TextKind, list_days, load_batches, load_brief, load_day, load_roster, load_vendors
from .llm import LLM, LLMSettings
from .matching import match_sheet, resolve_attendance
from .models import (
    Alert, Approval, ApprovalSubject, Batch, Decision, EventKind, MessageDraft, MessageStatus, Payer,
    PlanVersion, PlanStatus, ReviewItem, ReviewKind, ReviewStatus, Skill, Source, Stage, Trainee,
    TraineeState, UpdateEvent, Vendor,
)
from .reader import ReadResult, read_texts
from .runner import RunnerOutput, _derive_stages, run_day as apply_day
from .state_machine import drop_trainee, plan_change_impact
from .trace import Tracer, step

ACCOUNT_LEAD = "account_lead"
COORDINATOR = "coordinator"


class PlanImpact(BaseModel):
    """What a plan change does to trainees who are already part-way through."""
    from_version: int
    to_version: int
    added_skills: list[str]
    trainees_checked: int
    moved_back: list[str] = Field(default_factory=list)          # trainee ids that fall back a stage
    rows: list[dict[str, Any]] = Field(default_factory=list)     # one line per trainee
    headline: str = ""


class DayResult(BaseModel):
    day: int
    already_done: bool = False
    complete: bool = True                      # False when a message could not be read: day stays open
    runner: RunnerOutput | None = None
    files_read: list[str] = Field(default_factory=list)
    failed_files: list[str] = Field(default_factory=list)
    repeated_files: list[str] = Field(default_factory=list)
    new_events: int = 0
    drafts: list[str] = Field(default_factory=list)            # draft ids
    proposed_plan_version: int | None = None
    impact: PlanImpact | None = None
    notes: list[str] = Field(default_factory=list)
    read_notes: list[str] = Field(default_factory=list)       # what the model got wrong or could not read


class DayState(TypedDict, total=False):
    """What flows between the nodes of the day graph."""
    day: int
    on: date
    folder: Path
    input: DayInput
    read: ReadResult
    states: dict[str, TraineeState]
    live: PlanVersion
    applied_ids: set[str]
    runner: RunnerOutput
    new_plan: PlanVersion | None
    impact: PlanImpact | None
    plan_review: list[ReviewItem]
    drafts: list[MessageDraft]
    result: DayResult


def _aid(*parts: str) -> str:
    return "ap-" + hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]


class Relay:
    """One project's coordinator. Holds the database, the model and the reference data."""

    def __init__(self, data_dir: str | Path, store: Store, llm: LLM | None = None, *,
                 project_code: str = "NL-01", client_name: str = "Northstar Logistics",
                 tracer: Tracer | None = None, clock=lambda: datetime.now(timezone.utc),
                 draft_llm: str | None = None):
        self.data = Path(data_dir)
        self.store = store
        self.llm = llm or LLM(LLMSettings(provider="off"))
        self.project_code = project_code
        self.client_name = client_name
        self.tracer = tracer
        self.clock = clock
        # which messages the model may word: all | summary | none  (default: only the client summary, 1 call a day)
        self.draft_llm = (draft_llm or os.environ.get("DRAFT_LLM", "summary")).strip().lower()
        if self.draft_llm not in drafter.LLM_SCOPES:
            raise ValueError(f"DRAFT_LLM must be one of {drafter.LLM_SCOPES}, got '{self.draft_llm}'")
        self.vendors: list[Vendor] = load_vendors(self.data)
        self.batches: list[Batch] = load_batches(self.data)
        self.roster: list[Trainee] = load_roster(self.data)
        self.days = {n: (on, folder) for n, on, folder in list_days(self.data / "updates")}
        self._ensure_trainees()
        self.day_graph = self._build_day_graph()

    # ------------------------------------------------------------------ setup
    def _ensure_trainees(self) -> None:
        have = {t.trainee_id for t in self.store.all_trainees()}
        with self.store.transaction():
            for t in self.roster:
                if t.trainee_id not in have:
                    self.store.save_trainee(TraineeState(trainee_id=t.trainee_id))

    def states(self) -> dict[str, TraineeState]:
        return {s.trainee_id: s for s in self.store.all_trainees()}

    def consents(self):
        return [c for s in self.states().values() for c in s.consents]

    def _approve(self, subject: ApprovalSubject, subject_id: str, decision: Decision, approver: str,
                 comment: str = "") -> Approval:
        a = Approval(approval_id=_aid(subject.value, subject_id, decision.value, approver, self.clock().isoformat()),
                     subject_type=subject, subject_id=subject_id, decision=decision, approver=approver,
                     comment=comment, decided_at=self.clock())
        self.store.add_approval(a)
        return a

    # ================================================================== PLAN LANE
    def start_project(self, brief_file: str = "brief_A_northstar.txt") -> planner.PlanResult:
        """Brief -> plan v1, saved as a draft (or awaiting approval). Does nothing if v1 already exists."""
        existing = self.store.get_plan(self.project_code, 1)
        placeholder = existing is not None and existing.created_by.startswith("code (model unavailable)")
        if existing and not placeholder:          # a placeholder from a model outage is replaced on the next try
            return planner.PlanResult(plan=existing, notes=["plan v1 already exists: nothing changed"])
        res = planner.draft_plan(
            load_brief(self.data / "briefs" / brief_file), source_name=brief_file, project_code=self.project_code,
            llm=self.llm, vendors=self.vendors, batches=self.batches,
            trainee_ids=[t.trainee_id for t in self.roster], tracer=self.tracer, now=self.clock())
        with self.store.transaction():
            self.store.save_plan(res.plan)
            for it in res.review_items:
                self.store.add_review_item(it)
        return res

    def decide_payer(self, version: int, skill: Skill, payer: Payer, *, decided_by: str = COORDINATOR) -> PlanVersion:
        """A human settles who pays for one training on a draft plan. Rules are re-checked, not skipped."""
        plan = self._plan(version)
        new, _ = planner.set_payer(plan, skill, payer, self.vendors, self.batches, self.consents(),
                                   [t.trainee_id for t in self.roster])
        self.store.save_plan(new)
        return new

    def approve_plan(self, version: int, approver: str, comment: str = "") -> PlanVersion:
        """Make a plan live. Refuses a plan with blocking problems or open questions, and a plan whose
        ABC spend is over the limit unless the account lead is the one approving."""
        plan = self._plan(version)
        if plan.status != PlanStatus.AWAITING_APPROVAL:
            raise ValueError(f"plan v{version} is '{plan.status.value}', not awaiting approval: "
                             f"settle the open questions and failed checks first")
        if plan.needs_account_lead_approval and approver != ACCOUNT_LEAD:
            raise PermissionError(f"ABC spend is {rules._inr(plan.abc_spend_inr)}, above "
                                  f"{rules._inr(rules.ABC_SPEND_LIMIT_INR)}: only the account lead can approve")
        with self.store.transaction():
            self._approve(ApprovalSubject.PLAN, f"{plan.project_code}-v{version}", Decision.APPROVED, approver, comment)
            live = self.store.make_plan_live(self.project_code, version)
        return live

    def reject_plan(self, version: int, approver: str, comment: str = "") -> PlanVersion:
        plan = self._plan(version)
        if plan.status == PlanStatus.LIVE:
            raise ValueError("a live plan is never changed: make a new version")
        plan.status = PlanStatus.REJECTED
        with self.store.transaction():
            self.store.save_plan(plan)
            self._approve(ApprovalSubject.PLAN, f"{plan.project_code}-v{version}", Decision.REJECTED, approver, comment)
        return plan

    def activate_plan(self, version: int, approver: str, comment: str = "") -> PlanImpact:
        """Approve a new plan version AND apply it to the trainees (the mid-flight change).
        Trainees who were ahead under the old plan fall back where a new training is now required."""
        old = self.store.live_plan(self.project_code)
        new = self.approve_plan(version, approver, comment)
        old_req = rules.required_skills(old) if old else []
        new_req = rules.required_skills(new)
        states = self.states()
        impact = self._impact(states, old_req, new_req, old.version if old else 0, new.version)
        out = RunnerOutput(day=max(self.store.days_done() or [0]))
        _derive_stages(states, new, out, plan_changed=True)
        with self.store.transaction():
            for s in states.values():
                self.store.save_trainee(s)
        return impact

    def _plan(self, version: int) -> PlanVersion:
        plan = self.store.get_plan(self.project_code, version)
        if plan is None:
            raise KeyError(f"plan v{version} does not exist")
        return plan

    def _impact(self, states: dict[str, TraineeState], old_req, new_req, v_from: int, v_to: int) -> PlanImpact:
        rows = plan_change_impact(states.values(), old_req, new_req)
        added = [s.value for s in new_req if s not in old_req]
        back = [r.trainee_id for r in rows if r.regressed]
        done_old = [r.trainee_id for r in rows if all(
            states[r.trainee_id].tracks.get(s) and states[r.trainee_id].tracks[s].stage.value in
            ("training_complete", "cert_pending", "certified") for s in old_req)]
        by_stage: dict[str, int] = {}
        for sk in old_req:
            for r in rows:
                tr = states[r.trainee_id].tracks.get(sk)
                key = f"{sk.value}: {tr.stage.value.replace('_', ' ') if tr else 'not started'}"
                by_stage[key] = by_stage.get(key, 0) + 1
        part_way = "; ".join(f"{n} {k}" for k, n in sorted(by_stage.items()))
        head = (f"Adding {', '.join(added) or 'nothing'}: all {len(rows)} active trainees now also need it. "
                f"Where they are today - {part_way}. "
                f"{len(done_old)} had already passed every existing training; {len(back)} would move back a stage.")
        return PlanImpact(from_version=v_from, to_version=v_to, added_skills=added, trainees_checked=len(rows),
                          moved_back=back, headline=head,
                          rows=[{"trainee_id": r.trainee_id, "old": r.old_stage.value, "new": r.new_stage.value,
                                 "note": r.note} for r in rows])

    # ================================================================== DAY LANE
    def run_day(self, n: int) -> DayResult:
        """Run one day through the graph. Safe to call twice."""
        if n in self.store.days_done():
            return DayResult(day=n, already_done=True, notes=[f"day {n} was already run: nothing changed"])
        if n not in self.days:
            raise KeyError(f"no update folder for day {n}")
        live = self.store.live_plan(self.project_code)
        if live is None:
            raise RuntimeError("no live plan: approve a plan before running the days")
        on, folder = self.days[n]
        out = self.day_graph.invoke({"day": n, "on": on, "folder": folder, "live": live})
        return out["result"]

    def run_all(self) -> list[DayResult]:
        return [self.run_day(n) for n in sorted(self.days)]

    # ------------------------------------------------------------------ nodes
    def _build_day_graph(self):
        g = StateGraph(DayState)
        g.add_node("ingest", self._n_ingest)
        g.add_node("read", self._n_read)
        g.add_node("plan_change", self._n_plan_change)
        g.add_node("apply", self._n_apply)
        g.add_node("draft", self._n_draft)
        g.add_node("persist", self._n_persist)
        g.add_edge(START, "ingest")
        g.add_edge("ingest", "read")
        g.add_conditional_edges("read", self._route_after_read, {"plan_change": "plan_change", "apply": "apply"})
        g.add_edge("plan_change", "apply")
        g.add_edge("apply", "draft")
        g.add_edge("draft", "persist")
        g.add_edge("persist", END)
        return g.compile()

    def _n_ingest(self, s: DayState) -> DayState:
        with step(self.tracer, "ingest", day=s["day"], input=str(s["folder"].name)) as st:
            di = load_day(s["folder"], s["day"], s["on"], vendors=self.vendors, batches=self.batches,
                          seen_hashes=self.store.seen_hashes())
            for p in di.problems:
                st.note(p)
            st.output = (f"{len(di.attendance)} attendance, {len(di.results)} result sheets, {len(di.texts)} texts, "
                         f"{len(di.repeats)} repeated files skipped")
        return {"input": di}

    def _absent_ids(self, di: DayInput) -> set[str]:
        absent: set[str] = set()
        for sheet in di.attendance:
            att = resolve_attendance(match_sheet(sheet.rows, self.roster))
            absent |= {t for t, present in att.items() if present is False}
        return absent

    def _n_read(self, s: DayState) -> DayState:
        di: DayInput = s["input"]
        rr = read_texts(di.texts, day=s["day"], llm=self.llm, trainees=self.roster,
                        absent_ids=self._absent_ids(di), tracer=self.tracer)
        return {"read": rr}

    @staticmethod
    def _route_after_read(s: DayState) -> str:
        has_change = any(e.kind == EventKind.CLIENT_CHANGE_REQUEST for e in s["read"].events)
        return "plan_change" if has_change else "apply"

    def _n_plan_change(self, s: DayState) -> DayState:
        """The client asked for a change: draft the next plan version and show its impact. Never goes live here."""
        live: PlanVersion = s["live"]
        versions = self.store.plan_versions(self.project_code)
        pending = [v for v in versions if v.version > live.version
                   and v.status in (PlanStatus.DRAFT, PlanStatus.AWAITING_APPROVAL)]
        if pending:
            return {"new_plan": None, "impact": None,
                    "plan_review": [], "result": DayResult(day=s["day"], notes=[
                        f"plan v{pending[-1].version} is already proposed: no second version made for the same request"])}
        di: DayInput = s["input"]
        doc = next((t for t in di.texts if t.kind == TextKind.CLIENT_EMAIL), None) or next(
            (t for t in di.texts if t.kind == TextKind.COORDINATOR_NOTE), None)
        if doc is None:
            return {"new_plan": None, "impact": None, "plan_review": []}
        res = planner.revise_plan(
            live, doc.text, source_name=doc.file, llm=self.llm, vendors=self.vendors, batches=self.batches,
            on=s["on"], consents=self.consents(), trainee_ids=[t.trainee_id for t in self.roster],
            tracer=self.tracer, now=self.clock(), day=s["day"])
        if not res.used_model or res.plan.version == live.version:
            return {"new_plan": None, "impact": None, "plan_review": res.review_items}
        return {"new_plan": res.plan, "plan_review": res.review_items}

    def _n_apply(self, s: DayState) -> DayState:
        states = {k: v.model_copy(deep=True) for k, v in self.states().items()}
        applied = {e.event_id for e in self.store.events(applied=True)}
        out = apply_day(s["input"], s["read"], states, s["live"], self.roster, applied_event_ids=applied,
                        tracer=self.tracer)
        for c in s["read"].consents:                       # keep each trainee's written answer on their own record
            st = states.get(c.trainee_id)
            if st and not any(x.skill == c.skill and x.answer == c.answer and x.max_fee_inr == c.max_fee_inr
                              for x in st.consents):
                st.consents = [x for x in st.consents if x.skill != c.skill] + [c]
        update: DayState = {"states": states, "applied_ids": applied, "runner": out}
        new_plan = s.get("new_plan")
        if new_plan is not None:                           # impact is measured AFTER today's results are in
            update["impact"] = self._impact(states, rules.required_skills(s["live"]), rules.required_skills(new_plan),
                                            s["live"].version, new_plan.version)
        return update

    def _n_draft(self, s: DayState) -> DayState:
        out: RunnerOutput = s["runner"]
        drafts = drafter.draft_day_messages(
            day=s["day"], on=s["on"], alerts=out.alerts, review_items=out.review_items + s["read"].review_items,
            states=s["states"], plan=s["live"], roster=self.roster, vendors=self.vendors,
            client_name=self.client_name, llm=self.llm, tracer=self.tracer, llm_scope=self.draft_llm)
        return {"drafts": drafts}

    def _n_persist(self, s: DayState) -> DayState:
        """The ONLY node that writes. One transaction: either the whole day is saved or none of it."""
        di: DayInput = s["input"]
        rr: ReadResult = s["read"]
        out: RunnerOutput = s["runner"]
        new_plan: PlanVersion | None = s.get("new_plan")
        failed = set(rr.failed_files)
        with step(self.tracer, "persist", day=s["day"], input=f"day {s['day']}") as st:
            with self.store.transaction():
                for e in rr.events:
                    e.applied = e.event_id in s["applied_ids"]
                    self.store.add_event(e)
                    if e.applied:
                        self.store.mark_event_applied(e.event_id)
                for a in out.alerts:
                    self.store.add_alert(a)
                reviews = out.review_items + rr.review_items + s.get("plan_review", [])
                self._recheck_pending_plans(s["states"], s["live"])
                if new_plan is not None:
                    reviews.append(self._plan_review_item(new_plan, s.get("impact"), s["day"]))
                    self.store.save_plan(new_plan)
                for it in reviews:
                    self.store.add_review_item(it)
                for d in s["drafts"]:
                    self.store.add_draft(d)
                for tid, state in s["states"].items():
                    self.store.save_trainee(state)
                # a file the model could not read is NOT marked as seen, so it can be read again later
                self.store.mark_files({f: h for f, h in di.file_hashes.items() if f not in failed}, s["day"])
                if not failed:
                    self.store.mark_day_done(s["day"])
            st.output = (f"saved: {len(rr.events)} events, {len(out.alerts)} alerts, {len(reviews)} review items, "
                         f"{len(s['drafts'])} drafts" + (f"; day left OPEN, unread: {sorted(failed)}" if failed else ""))
        res = s.get("result") or DayResult(day=s["day"])
        res.runner, res.complete = out, not failed
        res.files_read = [f for f in rr.files if f not in failed]
        res.failed_files, res.repeated_files = sorted(failed), [r.file for r in di.repeats]
        res.new_events, res.drafts = len(rr.events), [d.draft_id for d in s["drafts"]]
        if new_plan is not None:
            res.proposed_plan_version, res.impact = new_plan.version, s.get("impact")
        res.notes += di.problems
        res.read_notes = list(rr.notes)
        return {"result": res}

    def _recheck_pending_plans(self, states: dict[str, TraineeState], live: PlanVersion) -> None:
        """New written answers (e.g. the trainees' replies on fees) change the payer check of a plan that is
        still waiting. Re-run every check on it so the human sees the up-to-date reason."""
        consents = [c for st in states.values() for c in st.consents]
        for v in self.store.plan_versions(self.project_code):
            if v.version > live.version and v.status in (PlanStatus.DRAFT, PlanStatus.AWAITING_APPROVAL):
                fresh, _ = planner.recheck_plan(v, self.vendors, self.batches, consents, [t.trainee_id for t in self.roster])
                self.store.save_plan(fresh)

    def _plan_review_item(self, plan: PlanVersion, impact: PlanImpact | None, day: int) -> ReviewItem:
        blockers = [c.message for c in plan.checks if not c.passed and c.check != "abc_spend_limit"]
        qs = [q.question for q in plan.open_questions]
        text = (f"Client change: plan v{plan.version} proposed (status {plan.status.value}). "
                + (impact.headline + " " if impact else "")
                + (f"Blocking: {'; '.join(blockers)} " if blockers else "")
                + (f"Questions: {' | '.join(qs)}" if qs else ""))
        rid = "rv-" + hashlib.sha1(f"plan-change|{plan.project_code}|{plan.version}".encode()).hexdigest()[:10]
        return ReviewItem(item_id=rid, kind=ReviewKind.POLICY_QUESTION, day=day, summary=text.strip(),
                          evidence=[plan.tracks[-1].source] if plan.tracks and plan.tracks[-1].source else [])

    # ================================================================== HUMAN STEPS: messages
    def approve_draft(self, draft_id: str, approver: str = COORDINATOR, edited_body: str | None = None) -> MessageDraft:
        d = self._draft(draft_id)
        if d.status == MessageStatus.SENT:
            raise ValueError("this message was already sent and cannot change")
        with self.store.transaction():
            self.store.set_draft_status(draft_id, MessageStatus.APPROVED, edited_body)
            self._approve(ApprovalSubject.MESSAGE, draft_id,
                          Decision.EDITED if edited_body else Decision.APPROVED, approver)
        return self._draft(draft_id)

    def reject_draft(self, draft_id: str, approver: str = COORDINATOR, comment: str = "") -> MessageDraft:
        self._draft(draft_id)
        with self.store.transaction():
            if not self.store.set_draft_status(draft_id, MessageStatus.REJECTED):
                raise ValueError("this message was already sent and cannot change")
            self._approve(ApprovalSubject.MESSAGE, draft_id, Decision.REJECTED, approver, comment)
        return self._draft(draft_id)

    def send_draft(self, draft_id: str) -> bool:
        """'Send' = mark as sent. Only an approved draft, and only once. (No real email is sent in this build.)"""
        return self.store.mark_sent(draft_id)

    def _draft(self, draft_id: str) -> MessageDraft:
        d = self.store.get_draft(draft_id)
        if d is None:
            raise KeyError(f"draft {draft_id} does not exist")
        return d

    # ================================================================== HUMAN STEPS: drops
    def confirm_drop(self, trainee_id: str, approver: str = COORDINATOR, comment: str = "") -> TraineeState:
        state = self.store.get_trainee(trainee_id)
        if state is None:
            raise KeyError(trainee_id)
        if not state.drop_proposed and state.stage != Stage.DROPPED:
            raise ValueError(f"no drop is proposed for {trainee_id}: nothing to confirm")
        with self.store.transaction():
            drop_trainee(state, state.drop_reason or "confirmed by coordinator")
            self.store.save_trainee(state)
            self._approve(ApprovalSubject.DROP, trainee_id, Decision.APPROVED, approver, comment)
        return state

    def decline_drop(self, trainee_id: str, approver: str = COORDINATOR, comment: str = "") -> TraineeState:
        """The coordinator says no. The no-contact count restarts so the same drop is not proposed again tomorrow."""
        state = self.store.get_trainee(trainee_id)
        if state is None or not state.drop_proposed:
            raise ValueError(f"no drop is proposed for {trainee_id}")
        state.drop_proposed, state.drop_reason = False, None
        state.consecutive_no_contact_days = 0
        with self.store.transaction():
            self.store.save_trainee(state)
            self._approve(ApprovalSubject.DROP, trainee_id, Decision.REJECTED, approver, comment)
        return state

    def resolve_review(self, item_id: str, resolution: str, approver: str = COORDINATOR) -> None:
        with self.store.transaction():
            self.store.resolve_review_item(item_id, resolution)
            self._approve(ApprovalSubject.REVIEW_ITEM, item_id, Decision.APPROVED, approver, resolution)