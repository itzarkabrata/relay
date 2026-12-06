"""Drive the project from the command line. One step per command, every human decision is explicit.

    uv run python scripts/run_day.py plan                       # brief A -> plan v1 (draft for approval)
    uv run python scripts/run_day.py approve-plan 1             # a human approves (add --as account_lead if needed)
    uv run python scripts/run_day.py day 1                      # run one day (or: all)
    uv run python scripts/run_day.py status                     # trainees per stage, stuck, cost by payer
    uv run python scripts/run_day.py messages                   # drafts waiting for approval
    uv run python scripts/run_day.py approve-msg <id> [--body "edited text"]
    uv run python scripts/run_day.py send <id>                  # approved drafts only, once
    uv run python scripts/run_day.py reviews                    # everything the system would not guess
    uv run python scripts/run_day.py confirm-drop T03 | decline-drop T03
    uv run python scripts/run_day.py payer 2 Logic ABC          # settle who pays on a draft plan
    uv run python scripts/run_day.py activate-plan 2 --as account_lead

The database is DB_PATH from .env (default outputs/relay.db)."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from relay.db import Store
from relay.graph import ACCOUNT_LEAD, COORDINATOR, Relay
from relay.llm import LLM
from relay.models import MessageStatus, Payer, ReviewStatus, Skill
from relay.report import build_status, to_markdown
from relay.trace import Tracer


def build() -> Relay:
    store = Store(ROOT / os.environ.get("DB_PATH", "outputs/relay.db"))
    llm = LLM(store=store)
    tracer = Tracer(store, jsonl_path=ROOT / os.environ.get("TRACE_PATH", "outputs/trace.jsonl"))
    return Relay(ROOT / os.environ.get("DATA_DIR", "data"), store, llm, tracer=tracer)


def show_plan(p) -> None:
    print(f"Plan v{p.version}: {p.status.value} | headcount {p.headcount} | {p.work_mode} at {p.work_location}")
    for t in p.tracks:
        print(f"  {t.skill.value}: {t.vendor_name} {t.batch_code} ({t.mode}), payer {t.payer.value if t.payer else 'NOT DECIDED'}, "
              f"fee {t.fee_per_trainee_inr}, certification {t.certification_required}")
    print(f"  ABC spend Rs {p.abc_spend_inr:,}" + ("  -> account lead must approve" if p.needs_account_lead_approval else ""))
    for c in p.checks:
        print(f"  [{'ok' if c.passed else 'FAIL'}] {c.check}: {c.message}")
    for q in p.open_questions:
        print(f"  ASK THE CLIENT: {q.question}  ({q.why_it_matters})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan").add_argument("brief", nargs="?", default="brief_A_northstar.txt")
    for name in ("approve-plan", "activate-plan"):
        p = sub.add_parser(name); p.add_argument("version", type=int)
        p.add_argument("--as", dest="who", default=COORDINATOR, choices=[COORDINATOR, ACCOUNT_LEAD])
    sub.add_parser("day").add_argument("n")
    sub.add_parser("status"); sub.add_parser("messages"); sub.add_parser("reviews")
    p = sub.add_parser("approve-msg"); p.add_argument("id"); p.add_argument("--body")
    sub.add_parser("send").add_argument("id")
    for name in ("confirm-drop", "decline-drop"):
        sub.add_parser(name).add_argument("trainee_id")
    p = sub.add_parser("payer"); p.add_argument("version", type=int); p.add_argument("skill", choices=[s.value for s in Skill])
    p.add_argument("payer", choices=[x.value for x in Payer])
    a = ap.parse_args()

    r = build()
    print(f"[model: {r.llm.label}]")
    try:
        if a.cmd == "plan":
            res = r.start_project(a.brief)
            show_plan(res.plan)
            for n in res.notes:
                print("note:", n)
        elif a.cmd == "approve-plan":
            show_plan(r.approve_plan(a.version, a.who))
        elif a.cmd == "activate-plan":
            print(r.activate_plan(a.version, a.who).headline)
        elif a.cmd == "payer":
            show_plan(r.decide_payer(a.version, Skill(a.skill), Payer(a.payer)))
        elif a.cmd == "day":
            for n in (sorted(r.days) if a.n == "all" else [int(a.n)]):
                res = r.run_day(n)
                if res.already_done:
                    print(f"day {n}: already done, nothing changed"); continue
                o = res.runner
                print(f"day {n}: {res.new_events} events, {len(o.alerts)} alerts, {len(o.review_items)} review items, "
                      f"{len(res.drafts)} drafts; repeated files skipped: {res.repeated_files or 'none'}")
                if not res.complete:
                    print(f"  DAY LEFT OPEN: could not read {res.failed_files}. Fix the model, then run day {n} again.")
                if res.proposed_plan_version:
                    print(f"  CLIENT CHANGE: plan v{res.proposed_plan_version} proposed. {res.impact.headline if res.impact else ''}")
        elif a.cmd == "status":
            print(to_markdown(build_status(r.store, r.roster)))
        elif a.cmd == "messages":
            for d in r.store.drafts():
                if d.status in (MessageStatus.DRAFT, MessageStatus.APPROVED):
                    print(f"\n[{d.draft_id}] {d.status.value} | day {d.created_day} | to {d.audience.value}:{d.recipient_ref} | "
                          f"{d.generated_by}\nSubject: {d.subject}\n{d.body}")
        elif a.cmd == "reviews":
            for i in r.store.review_items(status=ReviewStatus.OPEN):
                print(f"[{i.item_id}] day {i.day} {i.kind.value} {i.trainee_id or ''}: {i.summary}")
        elif a.cmd == "approve-msg":
            print("approved:", r.approve_draft(a.id, COORDINATOR, a.body).draft_id)
        elif a.cmd == "send":
            print("sent" if r.send_draft(a.id) else "NOT sent: it must be approved first, and it can only be sent once")
        elif a.cmd == "confirm-drop":
            print(f"{a.trainee_id} is now {r.confirm_drop(a.trainee_id).stage.value}")
        elif a.cmd == "decline-drop":
            r.decline_drop(a.trainee_id); print(f"{a.trainee_id}: drop declined, no-contact count restarted")
    except (ValueError, PermissionError, RuntimeError, KeyError) as e:
        print(f"STOPPED: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())