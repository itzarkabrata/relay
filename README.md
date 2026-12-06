# Relay: a coordinator that runs a trainee project end to end

Scenario B of the Junior Agentic Developer assessment. Relay turns a client's email into a **checked project plan**,
then runs the project **day by day**: reads vendor sheets, replies and coordinator notes, moves each trainee along
allowed steps only, spots who is stuck, and drafts messages. **A human approves the plan and every outgoing message.**

## Run it (three commands)

```
uv sync
copy .env.example .env        (macOS/Linux: cp .env.example .env)   then put your Gemini key in .env
uv run streamlit run app.py
```

Other commands: `uv run pytest -q` (tests) and `uv run python scripts/evaluate.py` (the 18-case evaluation, writes
`outputs/evaluation.md`). Step by step from a terminal: `uv run python scripts/run_day.py --help`.
Start from a clean slate by deleting `outputs/relay.db`.

### Hosted model or your own model

One line in `.env` switches the model, nothing else changes:

| `LLM_PROVIDER` | Runs on | Notes |
|---|---|---|
| `gemini` | Google's servers (free tier) | needs `GOOGLE_API_KEY`; this is what the evaluation below used |
| `ollama` | your machine | `ollama pull qwen2.5:1.5b`, then set `LLM_PROVIDER=ollama` |
| `off` | nowhere | no model: nothing is guessed, every unread message goes to the human queue |

The assessment guide asks that the finished system can run on a model you host yourself. The switch is built and
tested with a fake model, **but I have not yet measured how many of the 18 cases a small local model passes**: run
`scripts/evaluate.py` with `LLM_PROVIDER=ollama` and read the table (it says exactly which messages the model got wrong).

## What the model decides and what plain code decides

| The MODEL (reads and words) | CODE (everything with a right answer) |
|---|---|
| Reads a client email and fills a small plan draft: trainings, who the email says pays, dates, what it is silent about | Picks vendor and batch, looks up fees, checks seats / timeline / certification / payer rules, adds up money, decides if the plan can go to a human |
| Reads one message (email, WhatsApp, note) and lists the events it reports, each with an exact quote | Checks the quote really is in the message; matches names to trainee IDs; decides how certain an event is; attendance and test scores are **never** read from text (they come from vendor sheets) |
| Words a message from a short list of facts | Chooses who gets a message and when, and writes every fact in it; rejects any wording that adds a number, drops a required date or name, or contains an email or phone |
| | All transitions, attendance (80%), pass mark (60), retests, drop rule, risk thresholds, costs |

Why: a wrong number or a wrong drop costs real money or a real person's place; a slightly clumsy sentence does not.
The model is never allowed to drop anyone, move a stage, approve anything or change a number.
Every model answer is **checked by code and retried with the exact reason it was rejected**; if the model is down or
keeps failing, nothing is guessed: the message goes to the human review queue and the day stays open until it is read.

## The hard parts

**Uncertain updates ("Rahul not well, may skip").** Every event carries a certainty: *confirmed*, *tentative* or *hearsay*,
and code fixes the certainty by the kind of event (hearsay stays hearsay however the model labels it). A tentative event
is stored as a flag on the trainee and changes no attendance; Rahul attends on day 4 and it never becomes an absence.
"Riya dropped? confirm" becomes a review item that says *NOT a drop*; her own email on day 5 is what proposes the drop.

**Memory across days.** Nothing replays history into a prompt. Each trainee has a small state record (stage per
training, attendance by date, attempts, no-contact days, nudges sent, tentative flags, their written fee answers) and
agents get facts computed from it. Events have deterministic IDs, so reading a message twice adds nothing.

**Money clarity.** Payer is stored **per training**, and each trainee's written consent is stored separately. The status page
shows cost by payer at any moment (and the plan screen shows ABC spend against the Rs 60,000 limit), with "not decided yet" shown as its own line, never hidden.

**Same day twice changes nothing.** Files are recognised by content and date (the RESEND of 18 Nov is a true repeat; 19 Nov
has the same content but a different date and is not). Every write is keyed. A day is saved in one database transaction. Evaluation case 18 feeds every day in twice and requires an identical result.

**A change mid-flight (day 3, Logic).** The live plan is never edited. The client's request makes plan **v2** and an
impact report (where every trainee is today). v1 keeps running until a human approves v2; approving it re-derives stages, so
a trainee who was ready for interview falls back to "In training" because Logic is now required.

## Rules I had to interpret (please confirm)

* **Trainee-paid Logic cannot work.** Payer rule 1 gives each training exactly one payer; only 6 of 20 trainees said yes, and
  consent was "up to Rs 3,000". Rule 2 needs written agreement from every trainee. So someone else pays, which is a decision for a human.
  If ABC pays it is Rs 40,000 + Rs 60,000 = Rs 100,000, above Rs 60,000, so the account lead must approve.
* **Drop by no contact.** The handbook is not explicit about when the 3 days start. I count working days from the first day
  with no contact and require 2 nudges; the proposal's text says what was counted. Every drop is only a proposal until the coordinator confirms.
* **Risk thresholds (mine, with reasons in `rules.py`):** 2 absences in a row = warn, 3 = high (a 3-session training cannot reach 80%
  after 2 misses); no reply for 2 working days = the "48 hours" idea; a trainee is flagged as soon as 80% is out of reach.
* **Failed retest** proposes "Not cleared" and asks the coordinator to confirm (the handbook does not say who confirms).
* **Certification fees** are counted only for trainees who passed the test so far (rule 6: charged only for those who sit the exam).
* **A trainee missing from a vendor sheet** (Nikhil, day 1) is flagged for review; no attendance value is invented.
* **Declining a drop** restarts the no-contact count so the same drop is not proposed again the next day.

## Evaluation

`scripts/evaluate.py` runs the plan, approves v1 as "coordinator (evaluation script)", runs all five days and checks 18 cases
against the **stored result** (not the model's wording): the traps in the pack plus plan checks, the Logic change, approvals and re-runs.
The cases are my own reading of the data pack, which has no answer key.
Last run with `gemini-3.5-flash-lite`: **18 of 18 pass** (`outputs/evaluation.md`). The unit tests use a scripted model, so they prove
the code, not the model; the evaluation is what proves the model.
When the model misreads something, the report lists the message and the reason (one real example: Gemini first labelled a client email as a WhatsApp consent; the check rejected it and the retry was right).

## Privacy

Email addresses and phone numbers are removed before any text reaches the model. **Names are still sent** (they are needed to tell trainees
apart), so with `gemini` they go to Google's hosted API; with `ollama` nothing leaves the machine. No message contains an email address or phone number (a check, and evaluation case 17), and
trainee-facing messages never mention dropping.

## Known limits

* Sending is simulated: an approved message is only marked as sent. No real email or WhatsApp is sent.
* Plan changes for a training that is already in the plan (not a new one) become a question for a human, not an automatic edit.
* One project at a time (`NL-01`); `Client` and `Project` are configuration, not database tables.
* The first reading of a message by a small model may need retries; the day stays open until every message is read.

## Where things are

```
app.py                  Streamlit screen (plan, days, messages, needs-you, status, trace)
src/relay/models.py     every data shape                src/relay/state_machine.py  allowed transitions
src/relay/rules.py      all the rules, as code          src/relay/planner.py        brief -> plan, change -> next version
src/relay/reader.py     message -> checked events       src/relay/matching.py       names -> trainee IDs
src/relay/runner.py     one day -> trainee state        src/relay/drafter.py        facts -> message drafts
src/relay/graph.py      the orchestrator + human steps  src/relay/report.py         end-of-week status
src/relay/db.py         SQLite (all SQL in one file)    src/relay/llm.py            Gemini / Ollama switch, retries, cache
src/relay/evaluation.py the 18 cases                    docs/behind_the_code.md     entity sketch + state machine (one page)
```