import csv
from pathlib import Path

import pytest

from relay.matching import (
    MatchMethod, SheetRow, match_name, match_sheet, resolve_attendance, review_items,
)
from relay.models import ReviewKind, Source, Trainee

DATA = Path(__file__).resolve().parents[1] / "data"
ROSTER = DATA / "roster" / "trainees_NL01.csv"
pytestmark = pytest.mark.skipif(not ROSTER.exists(), reason="copy the data pack into data/ first")


def roster() -> list[Trainee]:
    with open(ROSTER, newline="", encoding="utf-8-sig") as f:
        return [Trainee(**{k: v.strip() for k, v in r.items()}) for r in csv.DictReader(f)]


def sheet(path: Path) -> list[SheetRow]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = []
        for i, r in enumerate(csv.DictReader(f), start=2):
            rows.append(SheetRow(
                ref=f"row {i}", mention=r["trainee_name"].strip(),
                present=r["status"].strip().upper() == "P",
                source=Source(file=path.name, ref=f"row {i}", quote=r["trainee_name"].strip())))
        return rows


def skillcraft(day_folder: str, name: str) -> Path:
    return next(DATA.glob(f"updates/{day_folder}*/{name}"))


R = roster()


# ---- single names -------------------------------------------------------------
@pytest.mark.parametrize("written,expected", [
    ("Mohd Arif", "T07"),            # "Mohd" = Mohammed, "Khan" missing
    ("Debashis Mondal", "T09"),      # spelling differs from Debasish Mandal
    ("Kavya I.", "T10"),             # initial
    ("Lakshmi N", "T15"),
    ("Riya Sarma", "T11"),           # exact beats the lookalike
    ("Riya Sharma", "T02"),
    ("aditya  ROY", "T01"),          # case and spaces
])
def test_known_spellings_match_the_right_person(written, expected):
    m = match_name(written, R)
    assert m.trainee_id == expected, m.reason


def test_riya_with_only_an_initial_is_ambiguous_not_guessed():
    m = match_name("Riya S.", R)
    assert m.trainee_id is None and m.method == MatchMethod.AMBIGUOUS
    assert set(m.candidates) == {"T02", "T11"}


def test_a_typo_between_the_two_riyas_goes_to_a_human():
    m = match_name("Riya Sarmaa", R)
    assert m.trainee_id is None and m.method == MatchMethod.AMBIGUOUS


def test_stranger_is_unmatched():
    assert match_name("Gautam Rao", R).method == MatchMethod.UNMATCHED


def test_id_beats_an_ambiguous_name():
    m = match_name("Riya S.", R, trainee_id="T02")        # BizTalk sends the id
    assert m.trainee_id == "T02" and m.method == MatchMethod.ID and m.confidence == 1.0


def test_id_with_a_wrong_name_still_matches_but_warns():
    m = match_name("Sourav P.", R, trainee_id="T02")
    assert m.trainee_id == "T02" and m.confidence < 1.0 and "warning" in m.reason


def test_id_not_on_the_roster_is_unmatched():
    assert match_name("Someone", R, trainee_id="T99").trainee_id is None


def test_confirmed_alias_is_used():
    people = [t.model_copy(update={"aliases": ["Nik Prasad"]}) if t.trainee_id == "T12" else t for t in R]
    m = match_name("nik prasad", people)
    assert m.trainee_id == "T12" and m.method == MatchMethod.ALIAS


# ---- real vendor sheets ----------------------------------------------------------
def test_day1_skillcraft_has_19_names_and_nikhil_is_missing():
    rep = match_sheet(sheet(skillcraft("day1", "skillcraft_attendance_2026-11-16.csv")), R,
                      expected_ids=[t.trainee_id for t in R])
    assert len(rep.matched) == 19 and not rep.unmatched
    assert rep.missing_ids == ["T12"]


def test_day2_lakshmi_appears_twice_with_different_answers():
    rep = match_sheet(sheet(skillcraft("day2", "skillcraft_attendance_2026-11-17.csv")), R,
                      expected_ids=[t.trainee_id for t in R])
    assert not rep.unmatched and rep.missing_ids == []
    assert list(rep.conflicts) == ["T15"]
    att = resolve_attendance(rep)
    assert att["T15"] is None                       # not guessed
    assert att["T02"] is False and att["T11"] is True   # the two Riyas stay apart


def test_conflict_becomes_a_review_item_with_stable_id():
    rep = match_sheet(sheet(skillcraft("day2", "skillcraft_attendance_2026-11-17.csv")), R)
    a = review_items(rep, day=2, file="skillcraft_attendance_2026-11-17.csv")
    b = review_items(rep, day=2, file="skillcraft_attendance_2026-11-17.csv")
    assert [i.item_id for i in a] == [i.item_id for i in b]          # same input, same ids
    assert len(a) == 1 and a[0].kind == ReviewKind.DUPLICATE_ROW and a[0].trainee_id == "T15"


def test_same_person_twice_with_the_same_answer_is_only_a_duplicate():
    src = Source(file="x.csv")
    rows = [SheetRow(ref="row 2", mention="Aditya Roy", present=True, source=src),
            SheetRow(ref="row 3", mention="Aditya Roy", present=True, source=src)]
    rep = match_sheet(rows, R)
    assert "T01" in rep.duplicates and not rep.conflicts
    assert resolve_attendance(rep)["T01"] is True


def test_every_skillcraft_sheet_in_the_pack_matches_without_unmatched_rows():
    files = sorted(DATA.glob("updates/day*/skillcraft_attendance*.csv"))
    assert files
    for f in files:
        rep = match_sheet(sheet(f), R)
        assert not rep.unmatched, (f.name, [u.row.mention for u in rep.unmatched])