"""
matching.py - turn "the name as written in a vendor sheet or email" into a trainee id.

Order of trust (the first one that works wins, and we always say which one it was):
  1. the trainee id itself (BizTalk sends T01...), cross-checked against the name
  2. an exact name after normalising (case, dots, "Mohd" -> "Mohammed")
  3. a confirmed alias stored on the roster
  4. a close fuzzy match, ONLY if it is clearly better than the next best
Anything else is "ambiguous" or "unmatched": the code never guesses, it creates a
review item for the teaching/coordinator desk. Personal details (name) are used
here only to identify a person, never for any decision about them.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable
from enum import StrEnum

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from .models import ReviewItem, ReviewKind, Source, Trainee

# Thresholds we chose (and why):
FUZZY_ACCEPT = 0.85    # below this a spelling difference is too big to trust
FUZZY_MARGIN = 0.10    # the winner must beat the runner-up by this much,
                       # otherwise two roster people are too alike (the two Riyas)

_SYNONYMS = {"mohd": "mohammed", "md": "mohammed", "mohamed": "mohammed", "muhammad": "mohammed"}


class MatchMethod(StrEnum):
    ID = "id"
    EXACT = "exact_name"
    ALIAS = "alias"
    FUZZY = "fuzzy_name"
    AMBIGUOUS = "ambiguous"
    UNMATCHED = "unmatched"


class MatchResult(BaseModel):
    mention: str
    trainee_id: str | None
    confidence: float = Field(ge=0, le=1)
    method: MatchMethod
    reason: str
    candidates: list[str] = Field(default_factory=list)   # ids to show a human when unsure

    @property
    def matched(self) -> bool:
        return self.trainee_id is not None


# ---------------------------------------------------------------------------
# names
# ---------------------------------------------------------------------------
def _tokens(name: str) -> list[tuple[str, bool]]:
    """[(token, was_written_as_initial)] e.g. 'Kavya I.' -> [('kavya', False), ('i', True)]"""
    out: list[tuple[str, bool]] = []
    for raw in re.findall(r"[A-Za-z]+\.?", name):
        initial = raw.endswith(".") or len(raw) == 1
        tok = raw.rstrip(".").lower()
        out.append((tok if initial and len(tok) <= 2 else _SYNONYMS.get(tok, tok), initial and len(tok) <= 2))
    return out


def normalize_name(name: str) -> str:
    return " ".join(t for t, _ in _tokens(name))


def _token_score(tok: str, is_initial: bool, roster_tokens: list[str]) -> float:
    if is_initial:                                   # "I." fits any roster word starting with i
        return 1.0 if any(r.startswith(tok) for r in roster_tokens) else 0.0
    return max(fuzz.ratio(tok, r) / 100 for r in roster_tokens)


def name_score(mention: str, full_name: str) -> float:
    """0..1. 1.0 only when every written word fits. Extra roster words cost a little."""
    q, r = _tokens(mention), [t for t, _ in _tokens(full_name)]
    if not q or not r:
        return 0.0
    if [t for t, _ in q] == r:
        return 1.0
    total = sum(_token_score(t, ini, r) for t, ini in q) / len(q)
    return round(max(total - 0.01 * max(len(r) - len(q), 0), 0.0), 4)


# ---------------------------------------------------------------------------
# one name -> one trainee
# ---------------------------------------------------------------------------
def match_name(
    mention: str,
    trainees: Iterable[Trainee],
    *,
    trainee_id: str | None = None,
) -> MatchResult:
    """
    `trainees` should already be limited to the people who could be in this list
    (e.g. enrolled in that batch): a smaller pool means fewer wrong matches.
    If the sheet gives an id, pass it as `trainee_id`: the id decides, the name is a cross-check.
    """
    pool = list(trainees)
    mention = mention.strip()
    by_id = {t.trainee_id: t for t in pool}

    if trainee_id:
        t = by_id.get(trainee_id.strip().upper())
        if t is None:
            return MatchResult(mention=mention, trainee_id=None, confidence=0.0, method=MatchMethod.UNMATCHED,
                               reason=f"id {trainee_id} is not on the roster for this list")
        s = name_score(mention, t.full_name) if mention else 1.0
        note = "" if s >= FUZZY_ACCEPT else f" (warning: written name '{mention}' does not look like '{t.full_name}')"
        return MatchResult(mention=mention, trainee_id=t.trainee_id, confidence=1.0 if not note else 0.7,
                           method=MatchMethod.ID, reason=f"matched by id {t.trainee_id}{note}")

    if not mention:
        return MatchResult(mention=mention, trainee_id=None, confidence=0.0, method=MatchMethod.UNMATCHED,
                           reason="no name written")

    norm = normalize_name(mention)

    exact = [t for t in pool if normalize_name(t.full_name) == norm]
    if len(exact) == 1:
        return MatchResult(mention=mention, trainee_id=exact[0].trainee_id, confidence=1.0,
                           method=MatchMethod.EXACT, reason="exact name after normalising")

    alias = [t for t in pool if any(normalize_name(a) == norm for a in t.aliases)]
    if len(alias) == 1:
        return MatchResult(mention=mention, trainee_id=alias[0].trainee_id, confidence=1.0,
                           method=MatchMethod.ALIAS, reason="confirmed alias on the roster")

    scored = sorted(((name_score(mention, t.full_name), t.trainee_id) for t in pool), reverse=True)
    if not scored:
        return MatchResult(mention=mention, trainee_id=None, confidence=0.0, method=MatchMethod.UNMATCHED,
                           reason="nobody to match against")

    top, top_id = scored[0]
    perfect = [i for s, i in scored if s >= 0.999]      # e.g. "Riya S." fits both Riyas
    if len(perfect) > 1:
        return MatchResult(mention=mention, trainee_id=None, confidence=0.5, method=MatchMethod.AMBIGUOUS,
                           reason=f"'{mention}' fits {len(perfect)} people equally well", candidates=perfect)
    if top >= 0.999:
        return MatchResult(mention=mention, trainee_id=top_id, confidence=0.98, method=MatchMethod.EXACT,
                           reason="every written word fits one roster name (initials/short form)")

    runner = scored[1][0] if len(scored) > 1 else 0.0
    close = [i for s, i in scored[:3] if s >= 0.6]
    if top >= FUZZY_ACCEPT and (top - runner) >= FUZZY_MARGIN:
        return MatchResult(mention=mention, trainee_id=top_id, confidence=round(top, 2), method=MatchMethod.FUZZY,
                           reason=f"close spelling ({top:.2f}); next best only {runner:.2f}")
    if close:
        return MatchResult(mention=mention, trainee_id=None, confidence=round(top, 2), method=MatchMethod.AMBIGUOUS,
                           reason=f"best guess {top:.2f} vs {runner:.2f} is too close to trust", candidates=close)
    return MatchResult(mention=mention, trainee_id=None, confidence=round(top, 2), method=MatchMethod.UNMATCHED,
                       reason="no roster name is close enough")


# ---------------------------------------------------------------------------
# a whole vendor sheet
# ---------------------------------------------------------------------------
class SheetRow(BaseModel):
    ref: str                       # "row 15"
    mention: str
    trainee_id: str | None = None  # only for sheets that carry ids
    present: bool | None = None    # attendance sheets
    source: Source


class RowMatch(BaseModel):
    row: SheetRow
    match: MatchResult


class SheetReport(BaseModel):
    matched: list[RowMatch] = Field(default_factory=list)
    unmatched: list[RowMatch] = Field(default_factory=list)          # needs a human
    duplicates: dict[str, list[RowMatch]] = Field(default_factory=dict)   # same person twice, same answer
    conflicts: dict[str, list[RowMatch]] = Field(default_factory=dict)    # same person twice, different answer
    missing_ids: list[str] = Field(default_factory=list)             # expected but not on the sheet


def match_sheet(
    rows: Iterable[SheetRow],
    trainees: Iterable[Trainee],
    expected_ids: Iterable[str] | None = None,
) -> SheetReport:
    pool = list(trainees)
    report = SheetReport()
    seen: dict[str, list[RowMatch]] = defaultdict(list)

    for row in rows:
        rm = RowMatch(row=row, match=match_name(row.mention, pool, trainee_id=row.trainee_id))
        if rm.match.matched:
            report.matched.append(rm)
            seen[rm.match.trainee_id].append(rm)
        else:
            report.unmatched.append(rm)

    for tid, items in seen.items():
        if len(items) > 1:
            answers = {i.row.present for i in items}
            (report.conflicts if len(answers) > 1 else report.duplicates)[tid] = items

    if expected_ids is not None:
        report.missing_ids = sorted(set(expected_ids) - set(seen))
    return report


def resolve_attendance(report: SheetReport) -> dict[str, bool | None]:
    """trainee_id -> True/False, or None when the sheet contradicts itself (never guessed)."""
    out: dict[str, bool | None] = {}
    for rm in report.matched:
        tid = rm.match.trainee_id
        if tid in report.conflicts:
            out[tid] = None
        elif rm.row.present is not None:
            out[tid] = rm.row.present
    return out


def _item_id(*parts: str) -> str:
    return "rv-" + hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]


def review_items(report: SheetReport, *, day: int, file: str) -> list[ReviewItem]:
    """Review-queue entries for everything the code refused to guess. Same input -> same ids."""
    items: list[ReviewItem] = []
    for rm in report.unmatched:
        who = ", ".join(rm.match.candidates) or "nobody"
        items.append(ReviewItem(
            item_id=_item_id(file, rm.row.ref, rm.row.mention), kind=ReviewKind.AMBIGUOUS_NAME, day=day,
            summary=f"{file} {rm.row.ref}: '{rm.row.mention}' could not be matched safely ({rm.match.reason}). "
                    f"Possible: {who}",
            evidence=[rm.row.source]))
    for tid, group in report.conflicts.items():
        says = "; ".join(f"{g.row.ref} '{g.row.mention}' = {'present' if g.row.present else 'absent'}" for g in group)
        items.append(ReviewItem(
            item_id=_item_id(file, tid, "conflict"), kind=ReviewKind.DUPLICATE_ROW, day=day, trainee_id=tid,
            summary=f"{file}: {tid} appears {len(group)} times with different answers ({says}). Ask the vendor.",
            evidence=[g.row.source for g in group]))
    return items