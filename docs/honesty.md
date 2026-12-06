# Half a page of honesty

**What the small model is bad at.** I have watched a small model (Gemini Flash-Lite, while developing) misread real messages in four ways: it
returned no answer at all for an easy message; it reported an unnamed person ("one guy was sent back") as a named roster correction; it
missed one of two nudges in a single sentence; and it read a client email as a trainee's payer consent. A 3B local model is smaller still, so
I expect more of the same, plus broken JSON and invented quotes. [UPDATE AFTER THE LOCAL RUN: which cases `qwen2.5:3b` got wrong, and how often
a retry fixed them.] None of these can do damage, because the model's answer is only a proposal that code checks.

**What I moved from the model into code, and why.** Anything with a right answer is code: matching names to IDs, attendance and scores (taken from vendor
sheets, never from text), the 80% rule, the pass mark, retests, vendor choice, costs and payer rules, the drop rule, and every stage move. Two
decisions are also code on purpose: the *certainty* of an event is fixed by its kind (hearsay stays hearsay however the model labels it), and a
quote the model gives must really appear in the message. A wrong number or a wrong drop costs a real person, while an awkward sentence does not.

**What I would do with one more week or a bigger model.** Measure a 7B model against the 3B on the same 18 cases and keep the cheaper one
that still passes. Add more tricky cases of my own (mixed languages, two events in one sentence, a trainee replying about someone else). Send real
messages behind the approval step. Tune the risk thresholds with the coordinator, since they are my own choices. Quiet the repeated alerts for a training
that has already ended. Support more than one project and real sign-in for the two roles.

**Which AI tools helped.** Claude (Anthropic) wrote most of the code and tests with me, and an earlier draft of `runner.py` came from another assistant; I then
reviewed it and fixed real bugs in it (missing roster rows, duplicate rows, stale alerts). No AI tool runs inside the system except the local model.