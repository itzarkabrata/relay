# Behind the code: entities and the trainee state machine (one page)

## Entities

```mermaid
erDiagram
    CLIENT ||--o{ PROJECT : asks_for
    PROJECT ||--|{ PLAN_VERSION : has
    PLAN_VERSION ||--|{ TRAINING_TRACK : lists
    VENDOR ||--o{ TRAINING_TRACK : teaches
    PROJECT ||--|{ TRAINEE : enrols
    TRAINEE ||--|{ STAGE_STATE : "one overall + one per training"
    TRAINEE ||--o{ UPDATE_EVENT : "reported in"
    UPDATE_EVENT ||--o{ ALERT : "may raise"
    ALERT ||--o{ MESSAGE_DRAFT : "may lead to"
    PLAN_VERSION ||--o{ APPROVAL : "needs"
    MESSAGE_DRAFT ||--o{ APPROVAL : "needs"
    PROJECT ||--o{ RUN_LOG : records
```

| Entity | What it holds (in `models.py`) |
|---|---|
| **Client**, **Project** | client name and contact, project code `NL-01`, headcount, which plan version is live (configuration, not tables) |
| **Plan version** | version, status `draft / awaiting_approval / live / superseded / rejected`, `supersedes`, work mode and place, key dates, tracks, open questions for the client, rule-check results, ABC spend, "account lead must approve". **A live plan is never edited: a change is a new version** |
| **Training track** | skill (Computer, Business, Logic), vendor and batch, **one payer**, fee, certification needed, stages in order, the quote from the brief that asked for it |
| **Vendor** | skills taught, city, classroom/online, fee, certification offered and fee, seats per batch, batches (dates, seats left, test day) |
| **Payer rule** | code in `rules.py`, not data: one payer per training; trainee pays only if fee <= Rs 3,000 **and** every trainee agreed in writing; ABC pays Business by default; certification paid by whoever pays the training; ABC spend > Rs 60,000 needs the account lead; first retest free, no second |
| **Trainee** | id, name and contact (personal data, never used to decide), per-trainee state: overall stage, one **track state** per training (stage, attendance by date with *unknown* allowed, attempts, certification), no-contact days, nudges, tentative flags, written fee answers, drop proposed |
| **Stage state** | overall stage derived from the tracks, and one stage per training (diagram below) |
| **Update event** | deterministic id, day, kind (attendance, test, written drop notice, hearsay drop, maybe-absent, nudge, no contact...), **certainty** (confirmed / tentative / hearsay), trainee and match confidence, exact source file and quote, extracted by code or model, needs review |
| **Alert** | kind (absence streak, low attendance, test failed, retest failed or missed, no reply...), severity, the plain-language reason **and the rule that fired**, evidence |
| **Message draft** | kind (trainee nudge, retest notice, vendor escalation, client summary, client questions), audience, subject and body, written by model or template, `idempotency_key` (same message never drafted or sent twice), status `draft / approved / rejected / sent` |
| **Approval** | what (plan, message, drop, review item), decision (approved / rejected / edited), who (coordinator or account lead), when, comment |
| **Run log** | one line per agent step: which agent, input and output summary, duration, model used, whether its checks passed, the notes of every rejected model answer |

Also stored: **review items** (everything the system would not guess: ambiguous names, duplicate rows, hearsay, policy questions, unread messages).

## Trainee state machine

Each trainee has one state **per training**, because trainings run side by side. The overall stage is derived from them, so the two can never disagree.

```mermaid
stateDiagram-v2
    [*] --> enrolled
    enrolled --> in_training: first attendance
    enrolled --> dropped
    in_training --> training_complete: test passed, no certification
    in_training --> cert_pending: test passed, certification needed
    in_training --> retest_due: test failed, or missed with a valid reason
    in_training --> dropped
    retest_due --> training_complete: retest passed
    retest_due --> cert_pending: retest passed, certification needed
    retest_due --> not_cleared: retest failed (coordinator confirms)
    retest_due --> dropped
    cert_pending --> certified: exam passed
    cert_pending --> not_cleared: exam failed
    cert_pending --> dropped
    training_complete --> dropped
    certified --> dropped
    dropped --> [*]
    not_cleared --> [*]
```

**Overall stage** (handbook): Enrolled > In training > Training complete > Certification > **Ready for interview** > Interviewed > Shortlisted > Offered > Onboarded, or **Dropped** (any time) or **Not cleared**.
Ready for interview means every required training passed and no certification pending. Before the interview the stage can only move forward or out; the one backward move is allowed only when a **plan change adds a required training** (Logic on day 3).

**Rules on the arrows.** Pass mark 60 (60 passes). A test needs at least 80% of sessions held (4 of 5 is exactly 80%). One free retest within 7 days; there is no arrow from `retest_due` to another retest, so a second one can only be a human decision. Moving to the state you are already in does nothing, which is why feeding a day twice is safe.
**Dropped** only comes from the trainee's written notice, or 3 working days with no contact after 2 nudges. Hearsay never counts. The code only **proposes**; the coordinator confirms.
**Uncertain updates** (tentative, hearsay) never move a state; they are held as flags or review items until something confirmed arrives.