"""
ingest.py - read the data pack into typed rows. Plain code, no model.

What it does
  * loads the reference files (vendors, batches, roster) and the client briefs
  * finds the day folders (day1_2026-11-16 ...) and reads every file in one
  * attendance sheets and test-result sheets (CSV) become rows; BizTalk and
    SkillCraft use different columns, handled here so nothing else has to care
  * emails, notes and WhatsApp (txt) are kept as text for the reader agent
  * every file gets an identity hash (sheets: content + date; text: content). A file
    already seen (the day 4 RESEND sheet) comes back as a "repeat" and is NOT parsed again.
Anything it cannot read is reported in `problems`; nothing is dropped silently.
"""
from __future__ import annotations

import csv
import hashlib
import re
from datetime import date
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

from .matching import SheetRow
from .models import AttemptKind, Batch, Skill, Source, Trainee, Vendor

# ---------------------------------------------------------------------------
# reference files
# ---------------------------------------------------------------------------
def _csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def load_vendors(data_dir: Path) -> list[Vendor]:
    return [
        Vendor(
            vendor_id=r["vendor_id"], vendor_name=r["vendor_name"], city=r["city"], mode=r["mode"],
            skill=r["skill"], fee_per_trainee_inr=int(r["fee_per_trainee_inr"]),
            certification_offered=r["certification_offered"].lower() == "yes",
            certification_fee_inr=int(r["certification_fee_inr"]) if r["certification_fee_inr"] else None,
            seats_per_batch=int(r["seats_per_batch"]), contact_email=r["contact_email"])
        for r in _csv(Path(data_dir) / "reference" / "vendors.csv")
    ]


def load_batches(data_dir: Path) -> list[Batch]:
    return [
        Batch(
            vendor_id=r["vendor_id"], skill=r["skill"], batch_code=r["batch_code"],
            start=date.fromisoformat(r["start"]), end=date.fromisoformat(r["end"]),
            sessions=r["sessions"], test_day=date.fromisoformat(r["test_day"]),
            seats_left=int(r["seats_left"]), notes=r["notes"])
        for r in _csv(Path(data_dir) / "reference" / "vendor_batches.csv")
    ]


def load_roster(data_dir: Path, project_code: str = "NL01") -> list[Trainee]:
    return [Trainee(**r) for r in _csv(Path(data_dir) / "roster" / f"trainees_{project_code}.csv")]


def load_brief(path: Path) -> str:
    return read_text(Path(path))


def read_text(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n")


# ---------------------------------------------------------------------------
# hashing (idempotency)
# ---------------------------------------------------------------------------
def content_hash(path: Path) -> str:
    """Same content = same hash, even if line endings or trailing spaces differ."""
    text = read_text(path)
    norm = "\n".join(line.rstrip() for line in text.split("\n")).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def sheet_key(path: Path, on: date) -> str:
    """
    Identity of a vendor sheet = its content AND the day it is for.
    Why both: SkillCraft's sheets for 18 Nov and 19 Nov have exactly the same content
    (nobody's attendance changed), so content alone would wrongly skip 19 Nov as a repeat.
    The RESEND of 18 Nov has the same content AND the same date, so it is a true repeat.
    """
    return hashlib.sha256(f"{content_hash(path)}|{on.isoformat()}".encode()).hexdigest()


# ---------------------------------------------------------------------------
# shapes
# ---------------------------------------------------------------------------
class TextKind(StrEnum):
    COORDINATOR_NOTE = "coordinator_note"
    TRAINEE_EMAIL = "trainee_email"
    CLIENT_EMAIL = "client_email"
    VENDOR_EMAIL = "vendor_email"
    WHATSAPP = "whatsapp"
    OTHER = "other"


class ResultRow(BaseModel):
    ref: str
    mention: str
    trainee_id: str | None = None      # BizTalk sends ids, SkillCraft only names
    score: float | None = None
    absent: bool = False
    source: Source


class AttendanceSheet(BaseModel):
    file: str
    content_hash: str
    vendor_id: str | None
    skill: Skill | None
    batch_code: str | None
    on: date
    rows: list[SheetRow]


class ResultSheet(BaseModel):
    file: str
    content_hash: str
    vendor_id: str | None
    skill: Skill | None
    batch_code: str | None
    kind: AttemptKind
    on: date
    rows: list[ResultRow]


class TextDoc(BaseModel):
    file: str
    content_hash: str
    kind: TextKind
    vendor_id: str | None = None
    on: date
    text: str


class RepeatedFile(BaseModel):
    file: str
    same_as: str                       # where the identical content was seen first


class DayInput(BaseModel):
    day: int
    on: date
    folder: str
    attendance: list[AttendanceSheet] = Field(default_factory=list)
    results: list[ResultSheet] = Field(default_factory=list)
    texts: list[TextDoc] = Field(default_factory=list)
    repeats: list[RepeatedFile] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)
    file_hashes: dict[str, str] = Field(default_factory=dict)      # file name -> hash


# ---------------------------------------------------------------------------
# finding the days
# ---------------------------------------------------------------------------
_DAY_RE = re.compile(r"^day(\d+)_(\d{4}-\d{2}-\d{2})$")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BATCH_RE = re.compile(r"\b[A-Z]{2}-[A-Z]-\d+\b")


def list_days(updates_dir: Path) -> list[tuple[int, date, Path]]:
    out = []
    for p in Path(updates_dir).iterdir():
        m = _DAY_RE.match(p.name)
        if p.is_dir() and m:
            out.append((int(m[1]), date.fromisoformat(m[2]), p))
    return sorted(out)


# ---------------------------------------------------------------------------
# helpers that read file names and cells
# ---------------------------------------------------------------------------
def _vendor_from_name(name: str, vendors: list[Vendor]) -> str | None:
    low = name.lower()
    for v in vendors:
        if v.vendor_name.split()[0].lower() in low:
            return v.vendor_id
    return None


def _file_date(name: str, fallback: date) -> date:
    m = _DATE_RE.search(name)
    return date.fromisoformat(m[0]) if m else fallback


def _vendor_batch(vendor_id: str | None, on: date, batches: list[Batch]) -> Batch | None:
    """BizTalk sheets carry no batch code: take the vendor's batch that had started by that date."""
    if not vendor_id:
        return None
    started = [b for b in batches if b.vendor_id == vendor_id and b.start <= on]
    return max(started, key=lambda b: b.start) if started else None


def _present(cell: str) -> bool | None:
    c = cell.strip().upper()
    if c in ("P", "Y", "YES", "PRESENT"):
        return True
    if c in ("A", "N", "NO", "ABSENT"):
        return False
    return None


def _score(cell: str) -> tuple[float | None, bool, bool]:
    """-> (score, absent, readable). 'AB' and 'ABSENT' mean the trainee did not sit it."""
    c = cell.strip().upper()
    if c in ("AB", "ABSENT"):
        return None, True, True
    try:
        return float(c), False, True
    except ValueError:
        return None, False, False


def _text_kind(name: str) -> TextKind:
    n = name.lower()
    if n.startswith("coordinator"):
        return TextKind.COORDINATOR_NOTE
    if n.startswith("whatsapp"):
        return TextKind.WHATSAPP
    if "from_trainee" in n:
        return TextKind.TRAINEE_EMAIL
    if "from_client" in n:
        return TextKind.CLIENT_EMAIL
    if "from_vendor" in n:
        return TextKind.VENDOR_EMAIL
    return TextKind.OTHER


# ---------------------------------------------------------------------------
# parsing one sheet
# ---------------------------------------------------------------------------
def parse_attendance(path: Path, h: str, folder_date: date, vendors: list[Vendor],
                     batches: list[Batch], problems: list[str]) -> AttendanceSheet:
    rows_in = _csv(path)
    vendor_id = _vendor_from_name(path.name, vendors)
    on = _file_date(path.name, folder_date)
    rows: list[SheetRow] = []
    codes: set[str] = set()

    for i, r in enumerate(rows_in, start=2):
        mention = r.get("name") or r.get("trainee_name") or ""
        tid = r.get("abc_trainee_id") or None
        cell = r.get("present") or r.get("status") or ""
        present = _present(cell)
        if present is None:
            problems.append(f"{path.name} row {i}: cannot read attendance value '{cell}' ({mention})")
        if r.get("date"):                               # BizTalk repeats the date on every row
            on = date.fromisoformat(r["date"])
        if r.get("batch"):
            codes.add(r["batch"])
        rows.append(SheetRow(ref=f"row {i}", mention=mention, trainee_id=tid, present=present,
                             source=Source(file=path.name, ref=f"row {i}", quote=mention)))

    batch_code = next(iter(codes)) if len(codes) == 1 else None
    batch = next((b for b in batches if b.batch_code == batch_code), None) if batch_code else _vendor_batch(vendor_id, on, batches)
    if len(codes) > 1:
        problems.append(f"{path.name}: more than one batch code in one sheet: {sorted(codes)}")
    return AttendanceSheet(file=path.name, content_hash=h, vendor_id=vendor_id,
                           skill=batch.skill if batch else None,
                           batch_code=batch.batch_code if batch else batch_code, on=on, rows=rows)


def parse_results(path: Path, h: str, folder_date: date, vendors: list[Vendor],
                  batches: list[Batch], problems: list[str]) -> ResultSheet:
    rows_in = _csv(path)
    vendor_id = _vendor_from_name(path.name, vendors)
    on = _file_date(path.name, folder_date)
    kind = AttemptKind.RETEST if "retest" in path.name.lower() else AttemptKind.TEST
    rows: list[ResultRow] = []
    skills: set[Skill] = set()
    codes: set[str] = set()

    for i, r in enumerate(rows_in, start=2):
        mention = r.get("name") or r.get("trainee_name") or ""
        test = r.get("test", "")
        cell = r.get("score_out_of_100") or r.get("marks") or ""
        score, absent, readable = _score(cell)
        if not readable:
            problems.append(f"{path.name} row {i}: cannot read score '{cell}' ({mention})")
        if "retest" in test.lower():
            kind = AttemptKind.RETEST
        first = test.split()[0] if test.split() else ""
        if first in Skill._value2member_map_:
            skills.add(Skill(first))
        if m := _BATCH_RE.search(test):
            codes.add(m[0])
        rows.append(ResultRow(ref=f"row {i}", mention=mention, trainee_id=r.get("abc_trainee_id") or None,
                              score=score, absent=absent,
                              source=Source(file=path.name, ref=f"row {i}", quote=f"{mention}: {cell}")))

    batch_code = next(iter(codes)) if len(codes) == 1 else None
    batch = next((b for b in batches if b.batch_code == batch_code), None) if batch_code else _vendor_batch(vendor_id, on, batches)
    skill = next(iter(skills)) if len(skills) == 1 else (batch.skill if batch else None)
    if skill is None:
        problems.append(f"{path.name}: could not work out which skill these results are for")
    return ResultSheet(file=path.name, content_hash=h, vendor_id=vendor_id, skill=skill,
                       batch_code=batch.batch_code if batch else batch_code, kind=kind, on=on, rows=rows)


# ---------------------------------------------------------------------------
# one day
# ---------------------------------------------------------------------------
def load_day(
    folder: Path,
    day: int,
    on: date,
    *,
    vendors: list[Vendor],
    batches: list[Batch],
    seen_hashes: dict[str, str] | None = None,
) -> DayInput:
    """
    Read every file in a day folder. `seen_hashes` maps hash -> file name for content
    processed on earlier days (the caller keeps these in the database). A file whose
    content was seen before, or earlier in this same folder, is reported in `repeats`
    and is not parsed, so processing it again changes nothing.
    Files are read in a fixed order: attendance, then results, then text.
    """
    folder = Path(folder)
    seen = dict(seen_hashes or {})
    out = DayInput(day=day, on=on, folder=folder.name)

    def order(p: Path):
        n = p.name.lower()
        return (0 if p.suffix == ".csv" and "attendance" in n else 1 if p.suffix == ".csv" else 2, n)

    for path in sorted((p for p in folder.iterdir() if p.is_file()), key=order):
        is_sheet = path.suffix.lower() == ".csv"
        h = sheet_key(path, _file_date(path.name, on)) if is_sheet else content_hash(path)
        out.file_hashes[path.name] = h
        if h in seen:
            out.repeats.append(RepeatedFile(file=path.name, same_as=seen[h]))
            continue
        seen[h] = path.name
        try:
            n = path.name.lower()
            if path.suffix.lower() == ".csv" and "attendance" in n:
                out.attendance.append(parse_attendance(path, h, on, vendors, batches, out.problems))
            elif path.suffix.lower() == ".csv" and "result" in n:
                out.results.append(parse_results(path, h, on, vendors, batches, out.problems))
            elif path.suffix.lower() == ".txt":
                out.texts.append(TextDoc(file=path.name, content_hash=h, kind=_text_kind(path.name),
                                         vendor_id=_vendor_from_name(path.name, vendors),
                                         on=_file_date(path.name, on), text=read_text(path)))
            else:
                out.problems.append(f"{path.name}: unknown file type, skipped")
        except Exception as e:                       # a broken file must not stop the day
            out.problems.append(f"{path.name}: could not be read ({type(e).__name__}: {e})")
    return out