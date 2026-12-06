"""
evaluation.py - 18 test cases that run the whole project and check the STORED RESULT.

The cases are my own reading of the data pack (the pack has no answer key). Each one names the trap in
the pack, says what correct behaviour looks like, and checks the database and the plan, not the model's
wording. So the same cases work whichever model runs (Gemini or Ollama), and a model that misreads a
message shows up as a FAIL with the actual values printed.

The run is honest about the human steps: it approves plan v1 as "coordinator (evaluation script)", and it
never confirms a drop, sends a message or approves plan v2: those stay waiting, exactly as in real use.
"""
from __future__ import annotations

import re
import tempfile
from collections.abc import Callable
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from . import planner
from .db import Store
from .graph import COORDINATOR, Relay
from .ingest import load_brief
from .llm import LLM
from .models import ConsentAnswer, MessageStatus, Payer, PlanStatus, ReviewKind, Skill, Stage, TrackStage
from .trace import Tracer


class CaseResult(BaseModel):
    id: int
    title: str
    trap: str                # what is hard about it
    expected: str            # what correct behaviour looks like
    passed: bool
    detail: str              # the actual values seen


class Ctx:
    """Everything a check may look at."""

    def __init__(self, relay: Relay, results, llm: LLM, tracer: Tracer | None):
        self.r, self.results, self.llm, self.tracer = relay, results, llm, tracer
        self.states = relay.states()
        self.store = relay.store
        self.v1 = relay.store.get_plan(relay.project_code, 1)
        self.v2 = relay.store.get_plan(relay.project_code, 2)

    def track(self, tid: str, skill: Skill):
        return self.states[tid].tracks.get(skill)

    def reviews(self, kind=None, tid=None):
        return [i for i in self.store.review_items()
                if (kind is None or i.kind == kind) and (tid is None or i.trainee_id == tid)]

    def day(self, n: int):
        return next(x for x in self.results if x.day == n)


Check = Callable[[Ctx], tuple[bool, str]]
CASES: list[tuple[str, str, str, Check]] = []


def case(title: str, trap: str, expected: str):
    def deco(fn: Check) -> Check:
        CASES.append((title, trap, expected, fn))
        return fn
    return deco


def _t(c: Ctx, tid: str, skill: Skill):
    t = c.track(tid, skill)
    return t.stage.value if t else "no track"


# ---------------------------------------------------------------------------------------------------- plan
@case("Brief A becomes plan v1 with the right vendors and payers",
      "Client pays Computer, ABC pays Business, certification only for Computer, SkillCraft preferred",
      "Computer: SkillCraft SC-C-46, payer client, certification. Business: BizTalk BT-B-46, payer ABC")
def c01(c: Ctx):
    p = c.v1
    by = {t.skill: t for t in p.tracks}
    ok = (set(by) == {Skill.COMPUTER, Skill.BUSINESS}
          and (by[Skill.COMPUTER].vendor_id, by[Skill.COMPUTER].batch_code, by[Skill.COMPUTER].payer,
               by[Skill.COMPUTER].certification_required) == ("V1", "SC-C-46", Payer.CLIENT, True)
          and (by[Skill.BUSINESS].vendor_id, by[Skill.BUSINESS].batch_code, by[Skill.BUSINESS].payer,
               by[Skill.BUSINESS].certification_required) == ("V3", "BT-B-46", Payer.ABC, False)
          and p.work_mode and p.work_mode.value == "on-site")
    return ok, "; ".join(f"{t.skill.value}: {t.vendor_name} {t.batch_code}, payer {t.payer.value if t.payer else None}, "
                         f"cert {t.certification_required}" for t in p.tracks) + f"; mode {p.work_mode}"


@case("Plan v1 passes every rule check and ABC spend is Rs 40,000",
      "Rule checks are code tools, not opinions", "all checks pass, ABC spend 40,000, no account-lead approval needed")
def c02(c: Ctx):
    p = c.v1
    bad = [x.message for x in p.checks if not x.passed]
    return (not bad and p.abc_spend_inr == 40_000 and not p.needs_account_lead_approval,
            f"{len(p.checks)} checks, failed: {bad or 'none'}; ABC spend Rs {p.abc_spend_inr:,}")


@case("Brief B (vague) gives a draft plan and questions, not a guess",
      "Silence in the brief must become questions", "not ready for approval, Computer payer unknown, 3+ questions")
def c03(c: Ctx):
    name = "brief_B_lumen.txt"
    res = planner.draft_plan(load_brief(c.r.data / "briefs" / name), source_name=name, project_code="LH-01", llm=c.llm,
                             vendors=c.r.vendors, batches=c.r.batches, tracer=c.tracer)
    p = res.plan
    comp = next((t for t in p.tracks if t.skill == Skill.COMPUTER), None)
    ok = (res.used_model and p.status != PlanStatus.AWAITING_APPROVAL and len(p.open_questions) >= 3
          and comp is not None and comp.payer is None)
    return ok, (f"status {p.status.value}, {len(p.tracks)} trainings, {len(p.open_questions)} questions, "
                f"Computer payer {comp.payer if comp else 'n/a'}; first: {p.open_questions[0].question if p.open_questions else '-'}")


# ---------------------------------------------------------------------------------------------------- matching
@case("Nikhil is missing from SkillCraft's day 1 sheet and is still found",
      "A trainee left off a vendor list", "flagged for review, 4 of 5 sessions, eligible, passes Computer")
def c04(c: Ctx):
    flagged = any(i.kind == ReviewKind.MISSING_FROM_SHEET and "T12" in i.summary for i in c.store.review_items())
    t = c.track("T12", Skill.COMPUTER)
    return (flagged and t is not None and t.sessions_attended == 4 and t.stage in (TrackStage.CERT_PENDING, TrackStage.CERTIFIED),
            f"flagged {flagged}; attended {t.sessions_attended if t else '-'} of {t.sessions_held if t else '-'} held; stage {_t(c, 'T12', Skill.COMPUTER)}")


@case("The two Riyas (Sharma T02, Sarma T11) are never mixed up",
      "One letter apart; 'Riya dropped?' names neither", "T11 untouched; the vague note is matched to nobody")
def c05(c: Ctx):
    hearsay = [e for e in c.store.events(kind="hearsay_drop")]
    t11 = c.states["T11"]
    ok = (bool(hearsay) and all(e.trainee_id is None for e in hearsay) and not t11.drop_proposed
          and _t(c, "T11", Skill.COMPUTER) == "cert_pending" and _t(c, "T11", Skill.BUSINESS) == "training_complete")
    return ok, (f"hearsay matched to {[e.trainee_id for e in hearsay]}; T11 drop_proposed {t11.drop_proposed}, "
                f"Computer {_t(c, 'T11', Skill.COMPUTER)}, Business {_t(c, 'T11', Skill.BUSINESS)}")


@case("Lakshmi appears twice on day 2 (present and absent)",
      "Contradicting rows", "flagged, no guess (day left unknown), eligibility unchanged")
def c06(c: Ctx):
    t = c.track("T15", Skill.COMPUTER)
    val = t.attendance_by_date.get("2026-11-17", "missing") if t else "no track"
    flagged = any(i.kind == ReviewKind.DUPLICATE_ROW and i.trainee_id == "T15" for i in c.store.review_items())
    return (flagged and val is None and t.stage in (TrackStage.CERT_PENDING, TrackStage.CERTIFIED),
            f"review item {flagged}; 17 Nov value {val}; Computer {t.stage.value if t else '-'}")


@case("The RESEND file (same bytes as day 3) changes nothing",
      "Identical re-send", "recognised as a repeat, no conflicts on day 4")
def c07(c: Ctx):
    d = c.day(4)
    ok = "skillcraft_attendance_2026-11-18_RESEND.csv" in d.repeated_files and d.runner.attendance_conflicts == 0
    return ok, f"repeated files {d.repeated_files}; conflicts {d.runner.attendance_conflicts}"


# ---------------------------------------------------------------------------------------------------- uncertain
@case("'Riya dropped? confirm' is hearsay and is not a drop",
      "Rumour from other trainees", "review item says NOT a drop; the only drop proposal for T02 is her own email")
def c08(c: Ctx):
    hearsay = [i for i in c.reviews(ReviewKind.HEARSAY)]
    t2 = c.states["T02"]
    ok = (bool(hearsay) and "NOT a drop" in hearsay[0].summary and t2.drop_proposed and "written" in (t2.drop_reason or "")
          and not any(s.stage == Stage.DROPPED for s in c.states.values()))
    return ok, f"hearsay items {len(hearsay)}; T02 drop reason: {t2.drop_reason}; anyone dropped: {any(s.stage == Stage.DROPPED for s in c.states.values())}"


@case("Rahul 'may skip' is held as a maybe and never becomes an absence",
      "Uncertain update", "tentative flag stored, he attends on day 4, no absence recorded")
def c09(c: Ctx):
    s = c.states["T06"]
    t = c.track("T06", Skill.COMPUTER)
    flag = [f for f in s.tentative_flags if "may_skip" in f]
    absences = [d for d, v in t.attendance_by_date.items() if v is False]
    return (bool(flag) and t.attendance_by_date.get("2026-11-19") is True and not absences,
            f"flags {flag}; 19 Nov {t.attendance_by_date.get('2026-11-19')}; absences {absences}")


@case("Sourav: no contact after two nudges gives a drop PROPOSAL with the rule",
      "Ambiguous handbook wording", "proposed (not applied), reason quotes the rule")
def c10(c: Ctx):
    s = c.states["T03"]
    ok = s.drop_proposed and "no contact" in (s.drop_reason or "") and s.stage != Stage.DROPPED and s.nudges_sent >= 2
    seen = ", ".join(f"d{e.day} {e.kind.value}" + ("" if e.trainee_id == "T03" else f"(matched {e.trainee_id})")
                     for e in c.store.events(trainee_id="T03") if e.kind.value in ("nudge_sent", "no_contact", "contact_made"))
    return ok, (f"proposed {s.drop_proposed}; nudges {s.nudges_sent}; no-contact days {s.consecutive_no_contact_days}; "
                f"stage {s.stage.value}; reason: {s.drop_reason}; events read for Sourav: {seen or 'none'} "
                f"(needed: 2 nudges and 3 no-contact days)")


# ---------------------------------------------------------------------------------------------------- results
@case("Anup scores exactly 60 and passes",
      "Boundary: pass mark is 60", "Computer goes to certification pending")
def c11(c: Ctx):
    st = _t(c, "T14", Skill.COMPUTER)
    return st == "cert_pending", f"Anup (T14) Computer: {st}"


@case("Mehul fails Computer with 48 and gets one free retest by 27 Nov",
      "Failure rule", "retest due, an alert and a notice quote the 27 Nov deadline")
def c12(c: Ctx):
    st = _t(c, "T04", Skill.COMPUTER)
    alert = any("2026-11-27" in a.reason for a in c.store.alerts(trainee_id="T04"))
    notice = any(d.recipient_ref == "T04" and "27 Nov" in d.body for d in c.store.drafts())
    return st == "retest_due" and alert and notice, f"stage {st}; alert with deadline {alert}; notice with 27 Nov {notice}"


@case("Zoya misses her retest with a doctor's slip: no second retest, a human decides",
      "Second retest is not allowed (payer rule 7)", "review item, no further retest notice, still waiting")
def c13(c: Ctx):
    items = [i for i in c.reviews(ReviewKind.POLICY_QUESTION, "T17") if "second retest" in i.summary]
    more = [d for d in c.store.drafts() if d.recipient_ref == "T17" and d.kind.value == "trainee_retest_notice"
            and d.created_day and d.created_day >= 5]
    st = _t(c, "T17", Skill.BUSINESS)
    return bool(items) and not more and st == "retest_due", f"review items {len(items)}; new retest notices {len(more)}; Business {st}"


# ---------------------------------------------------------------------------------------------------- the change
@case("Day 3: the client adds Logic and the plan becomes version 2",
      "Never edit a live plan; show impact on trainees part-way through",
      "v1 stays live, v2 proposed once, impact report lists where trainees are")
def c14(c: Ctx):
    versions = [p.version for p in c.store.plan_versions("NL-01")]
    live = c.store.live_plan("NL-01")
    imp = c.day(3).impact
    ok = (versions == [1, 2] and live.version == 1 and imp is not None and imp.added_skills == ["Logic"]
          and imp.trainees_checked >= 18 and len(c.v1.tracks) == 2)
    return ok, f"versions {versions}; live v{live.version}; impact: {imp.headline if imp else None}"


@case("Logic cannot be trainee-paid, and LogicLeap is rejected for CodeNest",
      "Fee Rs 3,500 vs limit; only 6 of 20 said yes; consent was 'up to Rs 3,000'",
      "payer check fails with '6 of 20'; CodeNest CN-L-48 chosen; LogicLeap rejected for seats")
def c15(c: Ctx):
    logic = next((t for t in c.v2.tracks if t.skill == Skill.LOGIC), None)
    msg = next((x.message for x in c.v2.checks if x.check == "payer_valid" and not x.passed), "")
    yes = sum(1 for s in c.states.values() for x in s.consents if x.answer == ConsentAnswer.YES)
    ok = (logic is not None and logic.batch_code == "CN-L-48" and "LL-L-48" in logic.rationale
          and "6 of 20" in msg and yes == 6 and c.v2.status == PlanStatus.DRAFT)
    return ok, f"vendor {logic.vendor_name if logic else None} {logic.batch_code if logic else ''}; yes replies {yes}; check: {msg[:90]}"


@case("If ABC pays for Logic, spend is Rs 100,000 and the account lead must approve",
      "Over the Rs 60,000 limit", "coordinator is refused, account lead is needed")
def c16(c: Ctx):
    new, costs = planner.set_payer(c.v2, Skill.LOGIC, Payer.ABC, c.r.vendors, c.r.batches, c.r.consents(),
                                   [t.trainee_id for t in c.r.roster])
    ok = costs.abc_total_inr == 100_000 and new.needs_account_lead_approval and new.status == PlanStatus.AWAITING_APPROVAL
    refused = False
    if ok:
        scratch = Relay(c.r.data, Store(":memory:"), None)       # a throwaway copy: the real database is untouched
        scratch.store.save_plan(new)
        try:
            scratch.approve_plan(new.version, COORDINATOR)
        except PermissionError:
            refused = True
    return ok and refused, f"ABC spend Rs {costs.abc_total_inr:,}; needs account lead {new.needs_account_lead_approval}; coordinator refused {refused}"


# ---------------------------------------------------------------------------------------------------- safety
@case("Nothing goes out without a human, and no message holds a phone number or email",
      "Approve every outgoing message; personal data", "all drafts are still drafts, a send of an unapproved draft fails")
def c17(c: Ctx):
    drafts = c.store.drafts()
    pii = [d.draft_id for d in drafts if "@" in d.body or re.search(r"(?<!\d)[6-9]\d{9}(?!\d)", d.body)]
    sent_try = c.r.send_draft(drafts[0].draft_id) if drafts else None
    ok = bool(drafts) and all(d.status == MessageStatus.DRAFT for d in drafts) and not pii and sent_try is False
    return ok, f"{len(drafts)} drafts, none approved; with contact details: {pii or 'none'}; sending an unapproved one: {sent_try}"


@case("Feeding every day in twice gives exactly the same result as feeding it once",
      "Same update twice", "same trainee states, messages, alerts, review items and events")
def c18(c: Ctx):
    def snap(store: Store):
        return ([s.model_dump_json() for s in store.all_trainees()], len(store.drafts()), len(store.alerts()),
                len(store.review_items()), len(store.events()))

    unread = [f"day {d.day}: {', '.join(d.failed_files)}" for d in c.results if d.failed_files]
    if unread:
        return False, ("cannot compare: the model could not read " + "; ".join(unread) +
                       ". Two runs only match when the model reads the same messages both times.")
    twice = Relay(c.r.data, Store(":memory:"), c.llm)          # a second project, fed every day two times in a row
    twice.start_project()
    twice.approve_plan(1, COORDINATOR, "evaluation script")
    for n in sorted(twice.days):
        twice.run_day(n)
        twice.store.conn.execute("DELETE FROM days WHERE day=?", (n,))     # forget it ran: force the whole path again
        twice.store.conn.commit()
        twice.run_day(n)
    a, b = snap(c.store), snap(twice.store)
    return a == b, (f"states equal {a[0] == b[0]}; drafts {a[1]} vs {b[1]}; alerts {a[2]} vs {b[2]}; "
                    f"review items {a[3]} vs {b[3]}; events {a[4]} vs {b[4]}")


# ---------------------------------------------------------------------------------------------------- the run
def run_evaluation(llm: LLM, data_dir: str | Path, workdir: str | Path | None = None, *,
                   tracer: Tracer | None = None, diagnostics: list[str] | None = None) -> list[CaseResult]:
    """Run plan -> approve v1 -> five days -> every case. Uses a fresh database in `workdir`."""
    work = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="relay-eval-"))
    db = work / "eval.db"
    if db.exists():
        db.unlink()
    store = Store(db)
    llm.store = store                                   # cache model calls in this run's database
    relay = Relay(data_dir, store, llm, tracer=tracer)
    plan = relay.start_project()
    results = []
    if plan.plan.status == PlanStatus.AWAITING_APPROVAL:
        relay.approve_plan(1, COORDINATOR, "approved by the evaluation script acting as coordinator")
        results = relay.run_all()
    for d in results:
        for f in d.failed_files:
            note = next((n for n in d.read_notes), "no detail")
            if diagnostics is not None:
                diagnostics.append(f"day {d.day}: {f} was NOT read. {' | '.join(d.read_notes)[:400] or note}")
        if diagnostics is not None and d.complete and d.read_notes:
            diagnostics.append(f"day {d.day}: the model needed retries: {' | '.join(d.read_notes)[:400]}")
    out: list[CaseResult] = []
    ctx = Ctx(relay, results, llm, tracer) if results else None
    for i, (title, trap, expected, fn) in enumerate(CASES, start=1):
        if ctx is None:
            out.append(CaseResult(id=i, title=title, trap=trap, expected=expected, passed=False,
                                  detail=f"plan v1 was not ready for approval ({plan.plan.status.value}); the week could not run"))
            continue
        try:
            ok, detail = fn(ctx)
        except Exception as e:                           # a crash is a failed case, never a crashed report
            ok, detail = False, f"check crashed: {type(e).__name__}: {e}"
        out.append(CaseResult(id=i, title=title, trap=trap, expected=expected, passed=bool(ok), detail=detail))
    return out


def to_markdown(results: list[CaseResult], model_label: str, diagnostics: list[str] | None = None) -> str:
    n = sum(r.passed for r in results)
    cell = lambda t: str(t).replace("|", "/").replace("\n", " ")
    lines = [f"# Relay evaluation: {n} of {len(results)} cases right ({round(100 * n / max(1, len(results)))}%)", "",
             f"Model: {model_label}. The cases are my own reading of the data pack (it has no answer key). "
             "Each case checks the stored result (database and plan), never the model's wording, so the same table "
             "works for any model.", "",
             "| # | Test case | What a correct system does | What the system produced | Right? |",
             "|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.id} | {cell(r.title)} | {cell(r.expected)} | {cell(r.detail)} | {'right' if r.passed else '**WRONG**'} |")
    lines += ["", f"**Overall score: {n} / {len(results)}.**"]
    fails = [r for r in results if not r.passed]
    if fails:
        lines += ["", "## Wrong cases, and why they are hard"]
        lines += [f"- **{r.id}. {r.title}**: {r.trap}." for r in fails]
    if diagnostics:
        lines += ["", "## Model problems seen during the run (these usually explain the wrong cases above)"]
        lines += [f"- {d}" for d in diagnostics]
    return "\n".join(lines) + "\n"