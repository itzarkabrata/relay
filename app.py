"""
app.py - the coordinator's screen.   uv run streamlit run app.py

Everything a human must decide is here, and nothing happens without a click:
  1 Plan       approve the plan (account lead when ABC spend is over Rs 60,000), settle who pays, activate a change
  2 Days       run a day (the model reads, code decides, drafts appear)
  3 Messages   edit / approve / reject / send every message
  4 Needs you  drops (confirm or decline) and everything the system would not guess
  5 Status     trainees per stage, who is stuck and why, who pays for what
  6 Trace      what each agent did, how long, which model, which checks failed

The screen holds no logic of its own: every button calls a method of relay.graph.Relay.
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from relay.db import Store
from relay.graph import ACCOUNT_LEAD, COORDINATOR, Relay
from relay.llm import LLM
from relay.models import MessageStatus, Payer, PlanStatus, ReviewStatus, Skill
from relay.report import build_status, to_markdown
from relay.trace import Tracer

st.set_page_config(page_title="Relay: project coordinator", layout="wide")


@st.cache_resource
def get_relay(db_path: str) -> Relay:
    store = Store(db_path)
    llm = LLM(store=store)
    tracer = Tracer(store, jsonl_path=ROOT / os.environ.get("TRACE_PATH", "outputs/trace.jsonl"))
    return Relay(ROOT / os.environ.get("DATA_DIR", "data"), store, llm, tracer=tracer)


def attempt(label: str, fn, *args, **kw):
    """Run a human action; show a rule refusal as a message instead of a crash."""
    try:
        out = fn(*args, **kw)
        st.session_state["flash"] = f"{label}: done"
        return out
    except (ValueError, PermissionError, RuntimeError, KeyError) as e:
        st.session_state["flash"] = f"STOPPED ({label}): {e}"
        return None
    finally:
        st.rerun()


def plan_view(r: Relay, p, *, actor: str) -> None:
    badge = {"live": "LIVE", "awaiting_approval": "READY FOR APPROVAL", "draft": "DRAFT (not ready)",
             "superseded": "SUPERSEDED", "rejected": "REJECTED"}[p.status.value]
    st.markdown(f"#### Plan v{p.version}: {badge}")
    st.caption(f"{p.work_mode.value if p.work_mode else 'work mode unknown'} at {p.work_location or 'unknown'} | "
               f"headcount {p.headcount} | interview {p.key_dates.interview_date} | {p.change_reason or ''}")
    st.dataframe([{
        "Training": t.skill.value, "Vendor": f"{t.vendor_name or 'NONE'} {t.batch_code or ''}", "Mode": t.mode,
        "Payer": t.payer.value if t.payer else "NOT DECIDED", "Fee/trainee": t.fee_per_trainee_inr,
        "Certification": "yes" if t.certification_required else "no",
        "Stages": " > ".join(t.stages), "Why": (t.source.quote if t.source and t.source.quote else "")}
        for t in p.tracks], hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Rule checks (code, not the model)**")
        for c in p.checks:
            st.markdown(f"{'✅' if c.passed else '❌'} {c.message}")
    with c2:
        st.markdown(f"**ABC spend: Rs {p.abc_spend_inr:,}**" + ("  ⚠️ account lead must approve" if p.needs_account_lead_approval else ""))
        if p.open_questions:
            st.markdown("**Questions to ask the client**")
            for q in p.open_questions:
                st.markdown(f"- {q.question}  \n  _{q.why_it_matters}_")
    if p.status in (PlanStatus.DRAFT, PlanStatus.AWAITING_APPROVAL):
        with st.expander("Settle who pays for a training on this draft"):
            skill = st.selectbox("Training", [t.skill.value for t in p.tracks], key=f"ps{p.version}")
            payer = st.selectbox("Payer", [x.value for x in Payer], key=f"pp{p.version}")
            if st.button("Set payer and re-check everything", key=f"pb{p.version}"):
                attempt("set payer", r.decide_payer, p.version, Skill(skill), Payer(payer), decided_by=actor)
    if p.status == PlanStatus.AWAITING_APPROVAL:
        live = r.store.live_plan(r.project_code)
        is_change = live is not None and p.version > live.version
        label = f"Approve v{p.version} as {actor}" + (" and apply to trainees" if is_change else "")
        if st.button(label, type="primary", key=f"ap{p.version}"):
            attempt("approve plan", r.activate_plan if is_change else r.approve_plan, p.version, actor)
    elif p.status == PlanStatus.DRAFT:
        st.info("Not ready for approval: settle the questions and failed checks above first.")


# ---------------------------------------------------------------------------------------------- page
db_path = str(ROOT / os.environ.get("DB_PATH", "outputs/relay.db"))
r = get_relay(db_path)

st.title("Relay: running a trainee project, day by day")
with st.sidebar:
    st.header("Who is acting")
    actor = st.radio("Role", [COORDINATOR, ACCOUNT_LEAD], format_func=lambda x: {"coordinator": "Coordinator (Neha)",
                     "account_lead": "Account lead (Vikram)"}[x])
    st.caption(f"Model: {r.llm.label}  \nMessages worded by the model: {r.draft_llm}")
    st.caption(f"Days done: {r.store.days_done() or 'none'}  \nDatabase: {Path(db_path).name}")
    st.caption("Sending is simulated: a message is only marked as sent.")
if flash := st.session_state.pop("flash", None):
    (st.error if flash.startswith("STOPPED") else st.success)(flash)

t_plan, t_days, t_msg, t_need, t_stat, t_trace = st.tabs(
    ["1 Plan", "2 Days", "3 Messages", "4 Needs you", "5 Status", "6 Trace"])

with t_plan:
    versions = r.store.plan_versions(r.project_code)
    if not versions:
        st.write("No plan yet. The planner reads the client's email and drafts one; code checks it.")
        brief = st.selectbox("Brief", ["brief_A_northstar.txt", "brief_B_lumen.txt"])
        if st.button("Draft the plan", type="primary"):
            res = attempt("draft plan", r.start_project, brief)
    for p in reversed(versions):
        with st.container(border=True):
            plan_view(r, p, actor=actor)
    live = r.store.live_plan(r.project_code)
    if versions and live is None and versions[0].tracks == []:
        if st.button("The model was down: try drafting again"):
            attempt("draft plan", r.start_project)

with t_days:
    done = r.store.days_done()
    nxt = next((n for n in sorted(r.days) if n not in done), None)
    st.write("Each folder is what arrived at the end of that day. Running a day reads it, moves trainees only along "
             "allowed steps, raises alerts and drafts messages. Running it twice changes nothing.")
    if r.store.live_plan(r.project_code) is None:
        st.warning("Approve a plan first (tab 1).")
    elif nxt is None:
        st.success("All days are done. See tab 5.")
    elif st.button(f"Run day {nxt}", type="primary"):
        try:
            res = r.run_day(nxt)
            st.session_state["last_day"] = res
            st.session_state["flash"] = (f"Day {nxt}: {res.new_events} events, {len(res.runner.alerts)} alerts, "
                                         f"{len(res.drafts)} drafts" + ("" if res.complete else f". NOT READ: {res.failed_files}"))
        except (ValueError, RuntimeError, KeyError) as e:
            st.session_state["flash"] = f"STOPPED (run day {nxt}): {e}"
        st.rerun()
    res = st.session_state.get("last_day")
    if res:
        st.markdown(f"**Last run: day {res.day}**")
        st.write(f"Events read: {res.new_events} | alerts: {len(res.runner.alerts)} | review items: "
                 f"{len(res.runner.review_items)} | repeated files skipped: {res.repeated_files or 'none'}")
        if res.failed_files:
            st.error(f"The model could not read {res.failed_files}. The day stays open: fix the model and run it again. "
                     f"{' | '.join(res.read_notes)[:300]}")
        if res.proposed_plan_version:
            st.warning(f"Client change: plan v{res.proposed_plan_version} proposed. {res.impact.headline if res.impact else ''}")
        if res.runner.stage_changes:
            with st.expander(f"{len(res.runner.stage_changes)} stage changes"):
                st.write("\n".join(f"- {x}" for x in res.runner.stage_changes))
        for a in sorted(res.runner.alerts, key=lambda a: a.severity.value):
            st.markdown(f"- `{a.severity.value}` **{a.trainee_id}** {a.reason}  _(rule: {a.rule})_")
    st.divider()
    st.dataframe([{"Day": n, "Folder": r.days[n][1].name, "Status": "done" if n in done else "waiting"}
                  for n in sorted(r.days)], hide_index=True)

with t_msg:
    waiting = r.store.drafts(status=MessageStatus.DRAFT)
    approved = r.store.drafts(status=MessageStatus.APPROVED)
    st.write(f"{len(waiting)} waiting for approval, {len(approved)} approved and not sent. Nothing goes out until you approve.")
    for d in waiting:
        with st.container(border=True):
            st.markdown(f"**{d.subject}**  \n`day {d.created_day}` to **{d.audience.value}: {d.recipient_ref}** "
                        f"| written by {d.generated_by}")
            body = st.text_area("Message (edit before approving)", d.body, key=f"b{d.draft_id}", height=150)
            c1, c2, _ = st.columns([1, 1, 4])
            if c1.button("Approve", key=f"a{d.draft_id}", type="primary"):
                attempt("approve", r.approve_draft, d.draft_id, COORDINATOR, body if body != d.body else None)
            if c2.button("Reject", key=f"r{d.draft_id}"):
                attempt("reject", r.reject_draft, d.draft_id, COORDINATOR)
    for d in approved:
        with st.container(border=True):
            st.markdown(f"**{d.subject}** to {d.audience.value}: {d.recipient_ref} (approved)")
            st.text(d.body)
            if st.button("Send (simulated)", key=f"s{d.draft_id}"):
                attempt("send", r.send_draft, d.draft_id)
    sent = r.store.drafts(status=MessageStatus.SENT)
    if sent:
        with st.expander(f"{len(sent)} sent"):
            for d in sent:
                st.markdown(f"- {d.subject} to {d.recipient_ref}")

with t_need:
    states = r.states()
    names = {t.trainee_id: t.full_name for t in r.roster}
    drops = [s for s in states.values() if s.drop_proposed]
    st.subheader(f"Drops waiting for you ({len(drops)})")
    st.caption("Handbook: a trainee is Dropped only on their own written notice, or 3 working days with no contact after "
               "2 nudges. Hearsay is never enough. The coordinator confirms every drop.")
    for s in drops:
        with st.container(border=True):
            st.markdown(f"**{names.get(s.trainee_id)}** ({s.trainee_id}): {s.drop_reason}")
            c1, c2, _ = st.columns([1, 1, 4])
            if c1.button("Confirm drop", key=f"cd{s.trainee_id}", type="primary"):
                attempt("confirm drop", r.confirm_drop, s.trainee_id, COORDINATOR)
            if c2.button("Do not drop", key=f"dd{s.trainee_id}"):
                attempt("decline drop", r.decline_drop, s.trainee_id, COORDINATOR, "declined in the screen")
    items = [i for i in r.store.review_items(status=ReviewStatus.OPEN) if i.kind.value != "drop_proposal"]
    st.subheader(f"Things the system would not guess ({len(items)})")
    for i in items:
        with st.container(border=True):
            st.markdown(f"`{i.kind.value}` day {i.day} {i.trainee_id or ''}  \n{i.summary}")
            note = st.text_input("What you decided", key=f"n{i.item_id}")
            if st.button("Mark resolved", key=f"m{i.item_id}", disabled=not note.strip()):
                attempt("resolve", r.resolve_review, i.item_id, note.strip(), COORDINATOR)

with t_stat:
    s = build_status(r.store, r.roster, r.project_code)
    c = st.columns(4)
    c[0].metric("Days run", len(s.days_done))
    c[1].metric("Stuck", len(s.stuck))
    c[2].metric("Waiting for a person", sum(s.waiting.values()))
    c[3].metric("ABC spend (live plan)", f"Rs {s.cost_live.abc_total_inr:,}" if s.cost_live else "-")
    st.markdown(to_markdown(s))

with t_trace:
    st.write("Every agent step: what it got, what it produced, which model, and whether its checks passed.")
    rows = r.store.trace_entries()
    st.dataframe([{"Day": e.day, "Agent": e.agent, "Model": e.llm_provider, "ms": e.duration_ms, "Checks": e.checks_passed,
                   "Input": e.input_summary, "Output": e.output_summary, "Notes": " | ".join(e.check_notes)[:200]}
                  for e in reversed(rows)], hide_index=True, use_container_width=True)