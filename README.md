# Relay: a team of agents that runs a trainee project

Scenario B of the Junior Agentic Developer assessment. Relay turns a client's email into a **checked plan** that a
human approves, then runs the trainee project **day by day**: it reads vendor sheets, emails, WhatsApp replies and
coordinator notes, moves each trainee only along allowed steps, spots who is stuck, and drafts messages.
**A person approves the plan and every message.** The model runs **on your own laptop** (Ollama).

## Run it

You need two things installed first: [uv](https://docs.astral.sh/uv/) (it fetches the right Python) and
[Ollama](https://ollama.com/download) (open the app once so the server is running). Then, from this folder:

```
ollama pull qwen2.5:3b
uv sync
uv run streamlit run app.py
```

No `.env` file is needed: the defaults are local. The first call is slow (the model loads into memory); after that a
day takes a few minutes on a laptop CPU. On the Plan tab click **Draft the plan**, approve it, then click **Run day 1**, **Run day 2** and so on.

| Also useful | |
|---|---|
| `uv run pytest -q` | 252 tests (a scripted fake model, so they need no Ollama) |
| `uv run python scripts/evaluate.py` | the 18-case evaluation, writes `outputs/evaluation.md` |
| `uv run python scripts/run_day.py --help` | the same flow from a terminal |
| delete `outputs/relay.db` | start again from a clean slate |

## The model

* **Path:** *Host and build*. Ollama serves the model; the agents and the orchestrator are my own Python (LangGraph).
* **Model:** `qwen2.5:3b` (about 3 billion parameters), Ollama's default 4-bit build (about 2 GB, so it fits an 8 GB laptop;
  check with `ollama show qwen2.5:3b`). It is small enough to leave room for the app and follows JSON schemas better than the
  1B models I considered. A 7B model is better but tight on 8 GB.
* **Declared fallback:** Google Gemini, only for development and as a comparison. It is never used unless `.env` says
  `LLM_PROVIDER=gemini`. With it, **names are sent to Google** (emails and phone numbers are always removed first).
* **Switch:** one line in `.env` (see `.env.example`): `ollama`, `gemini`, or `off` (no model at all: everything unread goes to the human queue).

## The agents

An orchestrator (`graph.py`, a LangGraph state graph) decides what runs next and pauses for people.
Each agent has one job and passes **validated typed objects** (pydantic), not paragraphs.

| Agent | Kind | Job | Input | Output | Tool it uses |
|---|---|---|---|---|---|
| **Planner** `planner.py` | model + code | client email to draft plan; client change to the next plan version | brief text | `PlanDraft`, then `PlanVersion` with checks | vendor/batch lookup, cost calculator |
| **Reader** `reader.py` | model + code | one message to events, each with an exact quote | one email, WhatsApp or note | `UpdateEvent` (certainty, source, confidence) | quote verifier |
| **Matcher** `matching.py` | code | name as written to trainee ID | a name, the roster | `MatchResult` (id, confidence, method) | roster lookup, fuzzy match |
| **Runner** `runner.py` | code | applies sheets and events to trainee state | sheets, events, live plan | `TraineeState`, alerts | state machine, rules |
| **Risk spotter** `rules.py` | code | finds stuck and at-risk trainees | trainee states | `Alert` (reason + the rule that fired) | rule thresholds |
| **Drafter** `drafter.py` | model + code | facts to a message draft | facts computed by code | `MessageDraft` (model wording or template) | message check |
| **Reporter** `report.py` | code | end-of-week status | database | `WeeklyStatus` | SQLite |

(The design page numbers nine steps: it shows the plan checker and the file ingest separately.)

Human steps (the graph stops and waits): approve a plan, approve or reject every message, confirm every drop, resolve review items.
One design page with the drawing, the records, the agent state and the log entry: `docs/system_design.pdf`.

## What the model does and what plain code does

| MODEL (language and mess) | CODE (anything with a right answer) |
|---|---|
| Reads the client email into a small draft plan | Picks vendor and batch, checks seats, dates, certification, payer rules, adds up money |
| Reads a message into events with an exact quote | Checks the quote is really in the message; matches names; fixes the certainty by event kind |
| Words a message from a short list of facts | Decides who gets a message and when; rejects wording that adds a number, drops a fact, or leaks a contact detail |
| | Attendance (80%), pass mark (60), retests, drops, risk thresholds, stage moves, costs |

Attendance and scores are **never** read from text; they come from the vendor sheets. The model can never drop anyone,
move a stage, approve anything or change a number.

## The hard parts

**Uncertain updates.** Every event has a certainty (*confirmed*, *tentative*, *hearsay*) that code sets from the event's kind.
"Rahul not well, may skip tomorrow" is a held flag, not an absence. "Riya dropped? confirm" (heard from others, and "Riya" fits
two trainees) becomes a review item that says *not a drop*. Riya's own email on day 5 is what proposes the drop.

**Memory across days.** No history is replayed into a prompt. Each trainee carries a small state record (stage per training,
attendance by date, attempts, no-contact days, nudges sent, held flags, written fee answers). Agents get facts computed from it.

**Money.** The payer is stored per training and each trainee's written consent is stored separately. The status shows cost by
payer (ABC, client, trainee, and *not decided yet* on its own line). Trainee-pay needs a fee of Rs 3,000 or less **and** a written
yes from every trainee; ABC spend above Rs 60,000 needs the account lead.

**Same input twice.** Files are recognised by content, so the 18 Nov resend is a repeat. Events, alerts, review items and drafts have
deterministic IDs, writes are `INSERT OR IGNORE`, and a day is saved in one transaction.

**A change mid-flight (day 3, Logic).** A live plan is never edited. The client's email makes plan **v2** and an impact report; v1
keeps running until a human approves v2. The first v2 draft (trainees pay) fails the rules because only 6 of 20 agreed in writing.

## When the model fails

Every model call goes through one function (`llm.py`) with the same safety net:

1. the answer must match its pydantic schema (broken JSON is caught);
2. a content check can reject it (for example a quote that is not in the message: a made-up fact);
3. a rejected answer is **retried with the exact reason** shown to the model;
4. an event with model confidence below **0.6** goes to the human review queue instead of being applied;
5. if the model is slow, wrong or offline, the system says so in the trace, falls back to a template or a review item, and the day stays open until every message is read. It never crashes silently.

## Trace and evaluation

Every agent step writes one line to `outputs/trace.jsonl` and the database: agent, input, output, duration, whether its checks passed,
the notes of any rejected answer, and which model ran. The **Trace** tab shows it live.

`scripts/evaluate.py` runs the plan and all five days, then checks 18 cases against the **stored result** (not the model's wording):
plan correctness, name traps, duplicate rows, a resent file, hearsay, "maybe", the Logic change, money, approvals and re-runs.
The cases are my own reading of the data pack, which has no answer key. The table (case, what is correct, what the system produced,
right or wrong, score) is written to `outputs/evaluation.md`. See `docs/evaluation.md` for the results I recorded.

## Privacy

Emails and phone numbers are removed before any text reaches a model. With the default (Ollama) nothing leaves the machine.
Trainee-facing messages never mention dropping and no message contains an email or phone number (a check, and evaluation case 17).

## Assumptions to confirm, and limits

* **Trainee-paid Logic cannot work** under payer rules 1 and 2 (6 of 20 said yes), so someone else must pay: a human decision.
* **Drop by silence:** I count working days from the first day with no contact and require 2 nudges. Every drop is only a proposal until the coordinator confirms.
* **Risk thresholds are mine** (2 absences in a row = warn, 3 = high; no reply for 2 working days; flagged as soon as 80% is out of reach). Reasons are in `rules.py`.
* **A second retest is not allowed** (rule 7), so a missed retest with a valid reason (Zoya) goes to a human.
* **Certification fees** are counted only for trainees who have passed the test (rule 6).
* Sending is simulated: an approved message is only marked as sent. One project at a time (`NL-01`).
* The small model is weaker than a hosted one; see `docs/honesty.md` for what it gets wrong.

## Built with

AI coding assistants: Claude (Anthropic) for most of the code and tests, with an earlier draft of `runner.py` from another assistant that I then
reviewed and fixed. I can explain every file; `docs/system_design.pdf` is the map.

## Where things are

```
app.py                  Streamlit screen (plan, days, messages, needs you, status, trace)
src/relay/models.py     every data shape                src/relay/state_machine.py  allowed transitions
src/relay/rules.py      all rules as code               src/relay/planner.py        brief -> plan, change -> next version
src/relay/reader.py     message -> checked events       src/relay/matching.py       names -> trainee IDs
src/relay/runner.py     one day -> trainee state        src/relay/drafter.py        facts -> message drafts
src/relay/graph.py      the orchestrator + human steps  src/relay/report.py         end-of-week status
src/relay/db.py         SQLite (all SQL in one file)    src/relay/llm.py            Ollama / Gemini switch, retries, cache
src/relay/trace.py      the run log                     src/relay/evaluation.py     the 18 cases
docs/                   system_design.pdf, behind_the_code.md, evaluation.md, honesty.md, video_script.md
```