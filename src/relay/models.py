"""
models.py - every data shape in Relay (the "most important page").

Rules this file enforces:
  * Agents pass validated objects, never paragraphs.
  * Every fact can carry a Source (file + line/quote) and a confidence.
  * Money, attendance and pass/fail are NOT stored as model opinions: code
    fills them in. The LLM only returns the small *Draft/Candidate* shapes
    at the bottom of this file.
"""
from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, computed_field


# ----------------------------------------------------------------------------
# Enums
# ----------------------------------------------------------------------------
class Skill(StrEnum):
    COMPUTER = "Computer"
    BUSINESS = "Business"
    LOGIC = "Logic"


class Payer(StrEnum):
    ABC = "ABC"
    CLIENT = "client"
    TRAINEE = "trainee"


class WorkMode(StrEnum):
    ON_SITE = "on-site"
    OFF_SITE = "off-site"


class Stage(StrEnum):
    """Overall trainee stage (from the coordinator handbook)."""
    ENROLLED = "Enrolled"
    IN_TRAINING = "In training"
    TRAINING_COMPLETE = "Training complete"
    CERTIFICATION = "Certification"
    READY_FOR_INTERVIEW = "Ready for interview"
    INTERVIEWED = "Interviewed"
    SHORTLISTED = "Shortlisted"
    OFFERED = "Offered"
    ONBOARDED = "Onboarded"
    DROPPED = "Dropped"
    NOT_CLEARED = "Not cleared"


class TrackStage(StrEnum):
    """Stage of ONE trainee in ONE training track (Computer / Business / Logic)."""
    ENROLLED = "enrolled"
    IN_TRAINING = "in_training"
    RETEST_DUE = "retest_due"
    TRAINING_COMPLETE = "training_complete"
    CERT_PENDING = "cert_pending"
    CERTIFIED = "certified"
    NOT_CLEARED = "not_cleared"
    DROPPED = "dropped"


class Certainty(StrEnum):
    CONFIRMED = "confirmed"   # vendor sheet, written message from the trainee
    TENTATIVE = "tentative"   # "may skip tomorrow" - a maybe, changes nothing yet
    HEARSAY = "hearsay"       # "heard from the girls" - never enough on its own


class EventKind(StrEnum):
    ATTENDANCE = "attendance"
    TEST_RESULT = "test_result"
    RETEST_RESULT = "retest_result"
    WRITTEN_DROP_NOTICE = "written_drop_notice"
    HEARSAY_DROP = "hearsay_drop"
    MAYBE_ABSENT = "maybe_absent"
    NO_CONTACT = "no_contact"
    NUDGE_SENT = "nudge_sent"
    CONTACT_MADE = "contact_made"
    VALID_ABSENCE_REASON = "valid_absence_reason"
    ROSTER_CORRECTION = "roster_correction"
    PAYER_CONSENT = "payer_consent"
    CLIENT_CHANGE_REQUEST = "client_change_request"
    VENDOR_NOTICE = "vendor_notice"
    OTHER = "other"


class AttemptKind(StrEnum):
    TEST = "test"
    RETEST = "retest"


class ConsentAnswer(StrEnum):
    YES = "yes"
    NO = "no"
    UNCLEAR = "unclear"       # "how much exactly?", "will think"


class PlanStatus(StrEnum):
    DRAFT = "draft"
    AWAITING_APPROVAL = "awaiting_approval"
    LIVE = "live"
    SUPERSEDED = "superseded"
    REJECTED = "rejected"


class AlertKind(StrEnum):
    ABSENCE_STREAK = "absence_streak"
    LOW_ATTENDANCE = "low_attendance"
    TEST_FAILED = "test_failed"
    RETEST_FAILED_OR_MISSED = "retest_failed_or_missed"
    NO_REPLY = "no_reply"
    DROP_PROPOSED = "drop_proposed"
    DATA_CONFLICT = "data_conflict"
    UNMATCHED_NAME = "unmatched_name"
    PLAN_IMPACT = "plan_impact"
    SPEND_LIMIT = "spend_limit"


class Severity(StrEnum):
    INFO = "info"
    WARN = "warn"
    HIGH = "high"


class AlertStatus(StrEnum):
    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    CLOSED = "closed"


class MessageKind(StrEnum):
    TRAINEE_NUDGE = "trainee_nudge"
    TRAINEE_RETEST_NOTICE = "trainee_retest_notice"
    VENDOR_ESCALATION = "vendor_escalation"
    CLIENT_DAILY_SUMMARY = "client_daily_summary"
    CLIENT_QUESTIONS = "client_questions"


class Audience(StrEnum):
    TRAINEE = "trainee"
    VENDOR = "vendor"
    CLIENT = "client"


class MessageStatus(StrEnum):
    DRAFT = "draft"
    APPROVED = "approved"
    REJECTED = "rejected"
    SENT = "sent"


class ApprovalSubject(StrEnum):
    PLAN = "plan"
    MESSAGE = "message"
    DROP = "drop"
    REVIEW_ITEM = "review_item"


class Decision(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"
    EDITED = "edited"


class ReviewKind(StrEnum):
    AMBIGUOUS_NAME = "ambiguous_name"
    DUPLICATE_ROW = "duplicate_row"
    HEARSAY = "hearsay"
    DROP_PROPOSAL = "drop_proposal"
    POLICY_QUESTION = "policy_question"
    LOW_CONFIDENCE = "low_confidence"
    LLM_FAILURE = "llm_failure"
    MISSING_FROM_SHEET = "missing_from_sheet"


class ReviewStatus(StrEnum):
    OPEN = "open"
    RESOLVED = "resolved"


# ----------------------------------------------------------------------------
# Provenance: "where did this value come from?"
# ----------------------------------------------------------------------------
class Source(BaseModel):
    file: str
    ref: str | None = None      # e.g. "row 12" or "line 3"
    quote: str | None = None    # short exact text, if any


# ----------------------------------------------------------------------------
# Reference data (loaded from data/reference and data/roster)
# ----------------------------------------------------------------------------
class Vendor(BaseModel):
    vendor_id: str
    vendor_name: str
    city: str
    mode: str                          # classroom | online
    skill: Skill
    fee_per_trainee_inr: int
    certification_offered: bool
    certification_fee_inr: int | None = None
    seats_per_batch: int
    contact_email: str


class Batch(BaseModel):
    vendor_id: str
    skill: Skill
    batch_code: str
    start: date
    end: date
    sessions: str
    test_day: date
    seats_left: int
    notes: str = ""


class Trainee(BaseModel):
    """Roster row. Name/phone/email are PERSONAL data: never used for decisions."""
    trainee_id: str
    full_name: str
    phone: str
    email: str
    city: str
    sourced_from: str
    aliases: list[str] = Field(default_factory=list)   # confirmed alternate spellings


class Client(BaseModel):
    name: str
    contact_name: str
    contact_email: str


class Project(BaseModel):
    project_code: str                  # e.g. "NL-01"
    client: Client
    headcount: int
    live_plan_version: int | None = None


# ----------------------------------------------------------------------------
# The plan (versioned, never edited in place once live)
# ----------------------------------------------------------------------------
class KeyDates(BaseModel):
    training_start: date | None = None
    interview_date: date | None = None
    offers_by: date | None = None
    joining_date: date | None = None


class OpenQuestion(BaseModel):
    question: str
    why_it_matters: str


class CheckResult(BaseModel):
    """Output of ONE rule-check tool. Always produced by code, never by the LLM."""
    check: str                         # "vendor_teaches_skill", "seats_enough", ...
    track: Skill | None = None
    passed: bool
    message: str
    severity: Severity = Severity.INFO


class TrainingTrack(BaseModel):
    skill: Skill
    required: bool = True
    vendor_id: str | None = None
    vendor_name: str | None = None
    batch_code: str | None = None
    mode: str | None = None            # classroom | online
    payer: Payer | None = None         # exactly one payer per training
    fee_per_trainee_inr: int | None = None
    certification_required: bool = False
    certification_fee_inr: int | None = None
    start: date | None = None
    end: date | None = None
    test_day: date | None = None
    stages: list[str] = Field(default_factory=list)
    rationale: str = ""
    source: Source | None = None


class PlanVersion(BaseModel):
    project_code: str
    version: int
    status: PlanStatus = PlanStatus.DRAFT
    supersedes: int | None = None
    change_reason: str | None = None
    work_mode: WorkMode | None = None
    work_location: str | None = None
    headcount: int | None = None
    key_dates: KeyDates = Field(default_factory=KeyDates)
    tracks: list[TrainingTrack] = Field(default_factory=list)
    open_questions: list[OpenQuestion] = Field(default_factory=list)
    checks: list[CheckResult] = Field(default_factory=list)
    abc_spend_inr: int = 0                         # computed by code
    needs_account_lead_approval: bool = False      # computed by code
    created_at: datetime | None = None
    created_by: str = "llm+code"


# ----------------------------------------------------------------------------
# Trainee state (what the state machine moves)
# ----------------------------------------------------------------------------
class Attempt(BaseModel):
    kind: AttemptKind
    on: date
    score: float | None = None
    absent: bool = False
    absence_reason: str | None = None
    source: Source | None = None


class TrackState(BaseModel):
    trainee_id: str
    skill: Skill
    stage: TrackStage = TrackStage.ENROLLED
    # date (ISO string) -> True present / False absent / None = vendor sheets conflict
    attendance_by_date: dict[str, bool | None] = Field(default_factory=dict)
    attempts: list[Attempt] = Field(default_factory=list)
    cert_passed: bool | None = None

    @computed_field
    @property
    def sessions_held(self) -> int:
        return len(self.attendance_by_date)

    @computed_field
    @property
    def sessions_attended(self) -> int:
        return sum(1 for v in self.attendance_by_date.values() if v is True)

    @computed_field
    @property
    def unresolved_days(self) -> int:
        return sum(1 for v in self.attendance_by_date.values() if v is None)

    @computed_field
    @property
    def attendance_pct(self) -> float:
        if self.sessions_held == 0:
            return 0.0
        return round(self.sessions_attended / self.sessions_held, 4)

    @computed_field
    @property
    def retests_used(self) -> int:
        return sum(1 for a in self.attempts if a.kind == AttemptKind.RETEST)


class PayerConsent(BaseModel):
    trainee_id: str
    skill: Skill
    max_fee_inr: int | None = None     # "may cost you up to Rs 3,000" -> 3000
    answer: ConsentAnswer
    source: Source | None = None


class TraineeState(BaseModel):
    trainee_id: str
    stage: Stage = Stage.ENROLLED
    tracks: dict[Skill, TrackState] = Field(default_factory=dict)
    # memory across days: small counters instead of replaying history
    consecutive_no_contact_days: int = 0
    nudges_sent: int = 0
    last_contact_on: date | None = None
    drop_proposed: bool = False
    drop_reason: str | None = None
    tentative_flags: list[str] = Field(default_factory=list)   # "maybe" events held
    consents: list[PayerConsent] = Field(default_factory=list)
    summary: str = ""        # 1-2 lines handed to the LLM instead of full history


# ----------------------------------------------------------------------------
# Events, alerts, messages, approvals, review queue, trace
# ----------------------------------------------------------------------------
class UpdateEvent(BaseModel):
    event_id: str                      # deterministic hash -> same input twice = same id
    day: int
    event_date: date
    kind: EventKind
    certainty: Certainty = Certainty.CONFIRMED
    trainee_id: str | None = None      # None until matched
    trainee_mention: str | None = None # the name exactly as written in the source
    match_confidence: float = Field(default=1.0, ge=0, le=1)
    track: Skill | None = None
    present: bool | None = None
    score: float | None = None
    note: str = ""
    source: Source
    extracted_by: str = "code"         # "code" | "llm"
    confidence: float = Field(default=1.0, ge=0, le=1)
    needs_review: bool = False
    review_reason: str | None = None
    applied: bool = False


class Alert(BaseModel):
    alert_id: str
    day: int
    kind: AlertKind
    severity: Severity = Severity.WARN
    trainee_id: str | None = None
    reason: str                        # plain-language why
    rule: str                          # the threshold used, e.g. "absences >= 3"
    evidence: list[Source] = Field(default_factory=list)
    status: AlertStatus = AlertStatus.OPEN


class MessageDraft(BaseModel):
    draft_id: str
    idempotency_key: str               # same key twice -> no duplicate draft or send
    kind: MessageKind
    audience: Audience
    recipient_ref: str                 # trainee_id, vendor_id or "client"
    subject: str
    body: str
    based_on_alerts: list[str] = Field(default_factory=list)
    generated_by: str = "llm"          # "llm" | "template"
    status: MessageStatus = MessageStatus.DRAFT
    created_day: int | None = None


class Approval(BaseModel):
    approval_id: str
    subject_type: ApprovalSubject
    subject_id: str
    decision: Decision
    approver: str                      # "coordinator" | "account_lead"
    comment: str = ""
    decided_at: datetime | None = None


class ReviewItem(BaseModel):
    """The human review queue: anything the system will not guess."""
    item_id: str
    kind: ReviewKind
    day: int | None = None
    trainee_id: str | None = None
    summary: str
    evidence: list[Source] = Field(default_factory=list)
    status: ReviewStatus = ReviewStatus.OPEN
    resolution: str | None = None


class TraceEntry(BaseModel):
    """One line of the run log: which agent ran, what it did, how long, checks."""
    run_id: str
    day: int | None = None
    agent: str
    started_at: datetime
    duration_ms: int
    input_summary: str
    output_summary: str
    checks_passed: bool
    check_notes: list[str] = Field(default_factory=list)
    llm_provider: str | None = None
    error: str | None = None


# ----------------------------------------------------------------------------
# Shapes the LLM is allowed to return (small on purpose)
# Note: no money, fees, seats, pass/fail or dates of record are decided here.
# ----------------------------------------------------------------------------
class DraftTrack(BaseModel):
    skill: Skill
    certification_required: bool
    payer_hint: Payer | None = Field(
        default=None, description="Payer the brief states. null if the brief is silent."
    )
    vendor_preference: str | None = Field(
        default=None, description="Vendor name the client asked for, else null."
    )
    rationale: str
    evidence_quote: str | None = Field(
        default=None, description="Short exact quote from the text showing why this training is needed."
    )
    payer_quote: str | None = Field(
        default=None, description="Exact quote that states who pays. Required whenever payer_hint is set."
    )


class PlanDraft(BaseModel):
    work_mode: WorkMode | None = None
    work_location: str | None = None
    headcount: int | None = None
    key_dates: KeyDates = Field(default_factory=KeyDates)
    tracks: list[DraftTrack] = Field(default_factory=list)
    open_questions: list[OpenQuestion] = Field(default_factory=list)


class EventCandidate(BaseModel):
    trainee_mention: str | None = Field(
        default=None, description="Name exactly as written in the text, or null."
    )
    kind: EventKind
    certainty: Certainty = Field(
        description="confirmed only if stated directly by the trainee or a vendor sheet."
    )
    track: Skill | None = None
    note: str
    evidence_quote: str = Field(description="Short exact quote from the text.")
    confidence: float = Field(ge=0, le=1)
    consent: ConsentAnswer | None = Field(
        default=None, description="Only for payer_consent events: yes, no or unclear."
    )


class EventCandidates(BaseModel):
    events: list[EventCandidate] = Field(default_factory=list)


class MessageText(BaseModel):
    subject: str
    body: str