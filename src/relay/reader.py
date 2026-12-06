"""
reader.py - Agent 2: emails, WhatsApp chats and coordinator notes in, structured events out.

Who decides what (the split is the point of the design):
  MODEL  reads one message and lists what it reports ("Rahul may skip tomorrow", "YES I agree").
         Every event must carry an exact quote, and code checks the quote is really there.
  CODE   everything with a right answer: attendance and test scores are NEVER read from text
         (they come from vendor sheets); which person a name is (matching.py); how sure we are
         (certainty follows the event kind: hearsay stays hearsay however the model labels it);
         whether a coordinator note can be a "written notice" (it cannot); the fee a trainee
         agreed to (read from the message that was sent, not guessed); who is still unanswered
         in a WhatsApp chat (every sender must get exactly one event).
         The model never drops anyone, never changes a stage, never approves anything.

Privacy: email addresses and phone numbers are removed before the text goes to the model.
Safety: the message is wrapped as data, so instructions hidden inside it are ignored.

If the model is down or keeps giving bad output, the file is NOT guessed at: it goes to the
human review queue and can be read again later (event ids are deterministic, so re-reading
never creates duplicates).
"""
from __future__ import annotations

import hashlib
import re

from pydantic import BaseModel, Field

from .ingest import TextDoc, TextKind
from .llm import LLM, UNTRUSTED_RULE, LLMOutputError, LLMUnavailable, wrap_source
from .matching import MatchMethod, MatchResult, match_name
from .models import (
    Certainty, ConsentAnswer, EventCandidate, EventCandidates, EventKind, PayerConsent, ReviewItem,
    ReviewKind, Skill, Source, Trainee, UpdateEvent,
)
from .trace import Tracer, step

# Below this the model is guessing, so a person looks at the event (a threshold we chose).
CONFIDENCE_MIN = 0.6
MAX_EVENTS_PER_DOC = 25

K = EventKind
# The certainty of these is decided by the KIND, not by what the model says about itself.
CERTAINTY_BY_KIND = {
    K.WRITTEN_DROP_NOTICE: Certainty.CONFIRMED,
    K.HEARSAY_DROP: Certainty.HEARSAY,
    K.MAYBE_ABSENT: Certainty.TENTATIVE,
}
NOT_FROM_TEXT = {K.ATTENDANCE, K.TEST_RESULT, K.RETEST_RESULT}       # these come from vendor sheets
ABOUT_A_TRAINEE = {K.NUDGE_SENT, K.NO_CONTACT, K.CONTACT_MADE, K.WRITTEN_DROP_NOTICE, K.HEARSAY_DROP,
                   K.MAYBE_ABSENT, K.VALID_ABSENCE_REASON, K.ROSTER_CORRECTION, K.PAYER_CONSENT}
# which kinds of message may produce which event
ALLOWED_SOURCES = {
    K.WRITTEN_DROP_NOTICE: {TextKind.TRAINEE_EMAIL, TextKind.WHATSAPP},
    K.PAYER_CONSENT: {TextKind.TRAINEE_EMAIL, TextKind.WHATSAPP},
    K.CLIENT_CHANGE_REQUEST: {TextKind.CLIENT_EMAIL, TextKind.COORDINATOR_NOTE},
    K.VENDOR_NOTICE: {TextKind.VENDOR_EMAIL, TextKind.COORDINATOR_NOTE},
}

SYSTEM_READ = f"""You read ONE message about a training project and list the events it reports.
{UNTRUSTED_RULE}
The message is an email, a WhatsApp chat or a coordinator's notes. Report only what the text says.

For every event give: kind, trainee_mention (the trainee's name exactly as written, or null), certainty,
track (Computer, Business or Logic, only if the text says which training), note (one plain sentence),
evidence_quote (a short quote copied EXACTLY from the message) and confidence (0 to 1).

Kinds:
- nudge_sent: the coordinator sent a trainee a message or called to chase them. Example: "Messaged Dev on WhatsApp at 5pm".
- no_contact: a trainee cannot be reached or has not replied. Example: "Dev is not picking up".
- contact_made: a trainee was reached, replied, or turned up and is fine. Example: "Spoke to Asha, all fine".
- written_drop_notice: the TRAINEE wrote that they are leaving the training. Only in a message written by that trainee.
- hearsay_drop: someone says a trainee left or may have left, but it did not come from the trainee. Example: "heard Ravi quit", "Ravi dropped?".
- maybe_absent: a trainee MAY miss a session in the future, not confirmed. Example: "Meena unwell, might skip tomorrow".
- valid_absence_reason: a trainee gives a reason for missing a session or a test. Example: "had a hospital visit, has a slip".
- roster_correction: a trainee was left off or added to a vendor's list by mistake. Example: "Ali was left off the register".
- payer_consent: a trainee answers whether they agree to pay a fee. Set consent to yes, no or unclear
  (a question, or "will think", is unclear).
- client_change_request: the client asks to change the plan (add or remove a training, change a date).
- vendor_notice: a vendor tells us something (seats, fee, a resent file, a schedule).
- other: anything else worth recording that fits none of the above.

Rules:
- One sentence can hold several events. "Messaged Dev at 5pm, no reply" is a nudge_sent AND a no_contact: report both.
- Every separate message or call that chases a trainee is its own nudge_sent, including "2nd WhatsApp sent" or "called again".
- If a person is described but not named (for example "one guy was sent back from class"), set trainee_mention to null and use
  kind other. Never guess or invent a name, and never use a name that is not written in the message.
- Do NOT report attendance or test scores. They come from vendor sheets, never from text.
- Use a name exactly as written. Never add a surname that is not there. Never guess which person is meant.
- certainty: confirmed = stated as fact by the writer; tentative = may / might / not sure yet; hearsay = second-hand.
- In a WhatsApp chat give every person who wrote a message exactly one payer_consent event.
- Do not invent events. If the message has nothing to report, return an empty list.
- Do not decide anything (no drop, fail or approve). Only report what the text says."""


# ----------------------------------------------------------------------------
# small text helpers (plain code)
# ----------------------------------------------------------------------------
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")
_FROM = re.compile(r"^From:\s*([^<\n]+?)\s*(?:<|$)", re.M)
_WA_LINE = re.compile(r"^\[[^\]]+\]\s*([^:\n]+?):\s*(.+)$", re.M)
_OFFER = re.compile(r"up to Rs\.?\s*([\d,]+)", re.I)


def redact(text: str) -> str:
    """Remove email addresses and phone numbers before anything goes to the model."""
    return _PHONE.sub("[phone]", _EMAIL.sub("[email]", text))


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def _first(name: str) -> str:
    toks = _norm(name).split()
    return toks[0] if toks else ""


def sender_name(text: str) -> str | None:
    m = _FROM.search(text)
    return m[1].strip() if m else None


def whatsapp_senders(text: str) -> list[str]:
    seen: list[str] = []
    for m in _WA_LINE.finditer(text):
        name = m[1].strip()
        if name not in seen:
            seen.append(name)
    return seen


def offer_fee(text: str) -> int | None:
    """The fee the trainees were asked to agree to, read from the message that was sent."""
    m = _OFFER.search(text)
    return int(m[1].replace(",", "")) if m else None


def infer_skill(text: str) -> Skill | None:
    found = [s for s in Skill if re.search(rf"\b{s.value}\b", text, re.I)]
    return found[0] if len(found) == 1 else None


def _words_inside(small: str, big: str) -> bool:
    a, b = set(_norm(small).split()), set(_norm(big).split())
    return bool(a) and a <= b


def event_id(file: str, kind: EventKind, mention: str | None, quote: str) -> str:
    """Same message + same fact = same id, so reading it twice never duplicates anything."""
    raw = "|".join([file, kind.value, _norm(mention or ""), _norm(quote)])
    return "ev-" + hashlib.sha1(raw.encode()).hexdigest()[:10]


def _review_id(*parts: str) -> str:
    return "rv-" + hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]


# ----------------------------------------------------------------------------
# the content check: the model must prove its answers from the message
# ----------------------------------------------------------------------------
def make_check(text: str, doc: TextDoc):
    t = _norm(text)
    senders = whatsapp_senders(doc.text) if doc.kind == TextKind.WHATSAPP else []

    def check(r: EventCandidates) -> list[str]:
        problems: list[str] = []
        if len(r.events) > MAX_EVENTS_PER_DOC:
            problems.append(f"more than {MAX_EVENTS_PER_DOC} events: report only what the message says")
        consent_from: list[str] = []
        for i, e in enumerate(r.events, start=1):
            tag = f"event {i} ({e.kind.value})"
            if e.kind in NOT_FROM_TEXT:
                problems.append(f"{tag}: attendance and test scores come from vendor sheets, do not report them")
                continue
            q = _norm(e.evidence_quote)
            if not q or q not in t:
                problems.append(f"{tag}: evidence_quote must be copied exactly from the message")
            allowed = ALLOWED_SOURCES.get(e.kind)
            if allowed and doc.kind not in allowed:
                problems.append(f"{tag}: {e.kind.value} cannot come from a {doc.kind.value.replace('_', ' ')}"
                                + (" (a note about someone leaving that did not come from them is hearsay_drop)"
                                   if e.kind == K.WRITTEN_DROP_NOTICE else ""))
            if e.kind in ABOUT_A_TRAINEE and doc.kind != TextKind.TRAINEE_EMAIL:
                if not e.trainee_mention or _norm(e.trainee_mention) not in t:
                    problems.append(f"{tag}: trainee_mention must be a name written in the message. "
                                    f"If nobody is named, set trainee_mention to null and use kind other")
            if e.kind == K.PAYER_CONSENT:
                if e.consent is None:
                    problems.append(f"{tag}: consent must be yes, no or unclear")
                if senders and e.trainee_mention:
                    if not any(_words_inside(e.trainee_mention, s) or _words_inside(s, e.trainee_mention)
                               for s in senders):
                        problems.append(f"{tag}: '{e.trainee_mention}' did not write any message in this chat")
                    consent_from.append(e.trainee_mention)
        for s in senders:
            if not any(_words_inside(m, s) or _words_inside(s, m) for m in consent_from):
                problems.append(f"no payer_consent event for the message from {s}")
        return problems

    return check


# ----------------------------------------------------------------------------
# result type
# ----------------------------------------------------------------------------
class ReadResult(BaseModel):
    files: list[str] = Field(default_factory=list)
    events: list[UpdateEvent] = Field(default_factory=list)
    consents: list[PayerConsent] = Field(default_factory=list)
    review_items: list[ReviewItem] = Field(default_factory=list)
    failed_files: list[str] = Field(default_factory=list)      # not read: the model was down or kept failing
    llm: str = ""
    attempts: int = 0
    notes: list[str] = Field(default_factory=list)

    @property
    def used_model(self) -> bool:
        return not self.failed_files


def _resolve(cand: EventCandidate, doc: TextDoc, trainees: list[Trainee]) -> tuple[MatchResult, str]:
    """Who is this? In an email the From line is the strongest clue: Riya Sharma signing 'Riya' is Riya Sharma."""
    mention = (cand.trainee_mention or "").strip()
    sender = sender_name(doc.text) if doc.kind == TextKind.TRAINEE_EMAIL else None
    if sender and (not mention or _first(mention) == _first(sender)):
        m = match_name(sender, trainees)
        if m.matched:
            return m, mention or sender
    return match_name(mention, trainees), mention


def _convert(
    cand: EventCandidate, doc: TextDoc, day: int, trainees: list[Trainee], absent_ids: set[str], notes: list[str],
) -> tuple[UpdateEvent, PayerConsent | None, ReviewItem | None]:
    kind = cand.kind
    quote = cand.evidence_quote.strip()

    certainty = CERTAINTY_BY_KIND.get(kind, cand.certainty)
    if certainty != cand.certainty:
        notes.append(f"{doc.file}: model called '{quote[:50]}' {cand.certainty.value}; "
                     f"corrected to {certainty.value} (certainty follows the event kind)")

    match: MatchResult | None = None
    mention = ""
    if kind in ABOUT_A_TRAINEE:
        match, mention = _resolve(cand, doc, trainees)

    reasons: list[str] = []
    if match is not None and not match.matched:
        reasons.append(f"could not tell who '{mention}' is: {match.reason}")
    if cand.confidence < CONFIDENCE_MIN:
        reasons.append(f"model confidence {cand.confidence:.2f} is below {CONFIDENCE_MIN}")

    track = cand.track or (infer_skill(doc.text) if kind == K.PAYER_CONSENT else None)
    eid = event_id(doc.file, kind, mention, quote)
    event = UpdateEvent(
        event_id=eid, day=day, event_date=doc.on, kind=kind, certainty=certainty,
        trainee_id=match.trainee_id if match else None, trainee_mention=mention or None,
        match_confidence=match.confidence if match else 1.0, track=track, note=cand.note.strip(),
        source=Source(file=doc.file, quote=quote), extracted_by="llm", confidence=cand.confidence,
        needs_review=bool(reasons) or kind == K.HEARSAY_DROP,
        review_reason="; ".join(reasons) or ("hearsay is never a drop" if kind == K.HEARSAY_DROP else None))

    consent = None
    if kind == K.PAYER_CONSENT and event.trainee_id and cand.consent and track:
        consent = PayerConsent(trainee_id=event.trainee_id, skill=track, max_fee_inr=offer_fee(doc.text),
                               answer=cand.consent, source=event.source)

    item = None
    evidence = [event.source]
    if kind == K.HEARSAY_DROP:
        who = f"about {match.trainee_id}" if match and match.matched else (
            f"could be {', '.join(match.candidates) or 'nobody on the roster'}" if match else "")
        hint = ""
        if match and match.candidates:
            hits = [c for c in match.candidates if c in absent_ids]
            if len(hits) == 1:
                hint = f" Only {hits[0]} was absent that day."
        item = ReviewItem(
            item_id=_review_id(eid, "hearsay"), kind=ReviewKind.HEARSAY, day=day, trainee_id=event.trainee_id,
            summary=f"Hearsay, NOT a drop: '{quote}' ({doc.file}), {who}.{hint} "
                    f"Ask the trainee to confirm in writing.", evidence=evidence)
    elif match is not None and not match.matched:
        hint = ""
        hits = [c for c in match.candidates if c in absent_ids]
        if len(hits) == 1:
            hint = f" Only {hits[0]} was absent that day."
        item = ReviewItem(
            item_id=_review_id(eid, "name"), kind=ReviewKind.AMBIGUOUS_NAME, day=day,
            summary=f"{doc.file}: '{mention}' ({kind.value}) could be {', '.join(match.candidates) or 'nobody on the roster'}.{hint}",
            evidence=evidence)
    elif cand.confidence < CONFIDENCE_MIN:
        item = ReviewItem(
            item_id=_review_id(eid, "conf"), kind=ReviewKind.LOW_CONFIDENCE, day=day, trainee_id=event.trainee_id,
            summary=f"{doc.file}: low-confidence reading ({cand.confidence:.2f}) of '{quote}' as {kind.value}.",
            evidence=evidence)
    return event, consent, item


# ----------------------------------------------------------------------------
# the agent
# ----------------------------------------------------------------------------
def read_text_doc(
    doc: TextDoc,
    *,
    day: int,
    llm: LLM,
    trainees: list[Trainee],
    absent_ids: set[str] | frozenset[str] = frozenset(),
    tracer: Tracer | None = None,
) -> ReadResult:
    """Read ONE message. `absent_ids` = trainees the vendor sheets show absent that day (only used as a hint)."""
    out = ReadResult(files=[doc.file])
    redacted = redact(doc.text)
    user = (f"Message type: {doc.kind.value.replace('_', ' ')}. Date: {doc.on:%A %d %B %Y}.\n\n"
            + wrap_source(doc.file, redacted))

    with step(tracer, "reader", day=day, input=f"{doc.file} ({doc.kind.value})") as s:
        try:
            res = llm.structured(EventCandidates, system=SYSTEM_READ, user=user, tag=doc.file,
                                 check=make_check(redacted, doc), empty_ok=True)
        except (LLMUnavailable, LLMOutputError) as e:
            s.fail(f"model failed: {e}")
            s.llm = llm.label
            out.failed_files.append(doc.file)
            out.llm = llm.label
            out.notes = list(getattr(e, "notes", [])) or [str(e)]
            out.review_items.append(ReviewItem(
                item_id=_review_id("read-failure", doc.file, doc.content_hash), kind=ReviewKind.LLM_FAILURE, day=day,
                summary=f"Could not read {doc.file} with the model ({e}). Read it by hand; nothing was guessed.",
                evidence=[Source(file=doc.file)]))
            s.output = "not read: sent to the human review queue"
            return out

        s.llm = f"{res.provider}:{res.model}"
        out.llm, out.attempts, out.notes = s.llm, res.attempts, list(res.notes)
        for n in res.notes:
            s.note(n)

        seen: set[str] = set()
        for cand in res.output.events:
            event, consent, item = _convert(cand, doc, day, trainees, set(absent_ids), out.notes)
            if event.event_id in seen:
                continue
            seen.add(event.event_id)
            out.events.append(event)
            if consent:
                out.consents.append(consent)
            if item:
                out.review_items.append(item)
        for n in out.notes[len(res.notes):]:
            s.note(n)
        review = sum(1 for e in out.events if e.needs_review)
        s.output = f"{len(out.events)} events, {review} sent to review"
    return out


def read_texts(
    docs: list[TextDoc],
    *,
    day: int,
    llm: LLM,
    trainees: list[Trainee],
    absent_ids: set[str] | frozenset[str] = frozenset(),
    tracer: Tracer | None = None,
) -> ReadResult:
    """Read every text file of a day and merge the results."""
    total = ReadResult()
    for doc in docs:
        r = read_text_doc(doc, day=day, llm=llm, trainees=trainees, absent_ids=absent_ids, tracer=tracer)
        total.files += r.files
        total.events += r.events
        total.consents += r.consents
        total.review_items += r.review_items
        total.failed_files += r.failed_files
        total.attempts += r.attempts
        total.notes += r.notes
        total.llm = r.llm or total.llm
    return total