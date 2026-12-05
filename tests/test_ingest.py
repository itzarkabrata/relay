from datetime import date
from pathlib import Path

import pytest

from relay.ingest import (
    TextKind, content_hash, list_days, load_batches, load_brief, load_day, load_roster,
    load_vendors, sheet_key,
)
from relay.matching import match_name, match_sheet
from relay.models import AttemptKind, Skill

DATA = Path(__file__).resolve().parents[1] / "data"
pytestmark = pytest.mark.skipif(
    not (DATA / "updates").exists() or not (DATA / "reference" / "vendors.csv").exists(),
    reason="copy the data pack into data/ first")

if (DATA / "reference" / "vendors.csv").exists():
    VENDORS, BATCHES = load_vendors(DATA), load_batches(DATA)
    ROSTER = load_roster(DATA)
    DAYS = {d: (on, p) for d, on, p in list_days(DATA / "updates")}


def day(n, seen=None):
    on, folder = DAYS[n]
    return load_day(folder, n, on, vendors=VENDORS, batches=BATCHES, seen_hashes=seen)


def test_five_days_found_with_their_dates():
    assert sorted(DAYS) == [1, 2, 3, 4, 5]
    assert DAYS[1][0] == date(2026, 11, 16) and DAYS[5][0] == date(2026, 11, 20)


def test_reference_files_load():
    assert len(VENDORS) >= 5 and len(ROSTER) == 20
    assert any(b.batch_code == "SC-C-46" for b in BATCHES)


def test_briefs_are_readable_text():
    brief = next((DATA / "briefs").glob("*A*.txt"))
    assert len(load_brief(brief)) > 100


def test_day1_two_attendance_sheets_with_skill_and_batch_worked_out():
    d = day(1)
    by_file = {s.file: s for s in d.attendance}
    sk = by_file["skillcraft_attendance_2026-11-16.csv"]
    bt = by_file["biztalk_attendance_2026-11-16.csv"]
    assert (sk.skill, sk.batch_code, len(sk.rows)) == (Skill.COMPUTER, "SC-C-46", 19)
    assert (bt.skill, bt.batch_code, len(bt.rows)) == (Skill.BUSINESS, "BT-B-46", 20)
    assert bt.rows[0].trainee_id == "T01" and sk.rows[0].trainee_id is None
    assert not d.problems and not d.repeats


def test_attendance_values_are_read_as_true_or_false():
    d = day(2)
    sk = next(s for s in d.attendance if s.file.startswith("skillcraft"))
    riya = next(r for r in sk.rows if r.mention == "Riya Sharma")
    assert riya.present is False
    bt = next(s for s in d.attendance if s.file.startswith("biztalk"))
    assert next(r for r in bt.rows if r.trainee_id == "T03").present is False


def test_day3_business_test_results():
    d = day(3)
    res = d.results[0]
    assert (res.skill, res.batch_code, res.kind, res.on) == (Skill.BUSINESS, "BT-B-46", AttemptKind.TEST, date(2026, 11, 18))
    by_id = {r.trainee_id: r for r in res.rows}
    assert by_id["T01"].score == 78
    assert by_id["T02"].absent and by_id["T02"].score is None
    assert by_id["T03"].absent


def test_day5_retest_and_computer_results():
    d = day(5)
    kinds = {r.file: r for r in d.results}
    retest = kinds["biztalk_retest_results_2026-11-20.csv"]
    assert retest.kind == AttemptKind.RETEST and retest.skill == Skill.BUSINESS
    by_id = {r.trainee_id: r for r in retest.rows}
    assert by_id["T05"].score == 68 and by_id["T17"].absent
    comp = kinds["skillcraft_test_results_2026-11-20.csv"]
    assert (comp.skill, comp.batch_code, comp.kind) == (Skill.COMPUTER, "SC-C-46", AttemptKind.TEST)
    by_name = {r.mention: r for r in comp.rows}
    assert by_name["Mehul Jain"].score == 48 and by_name["Anup Halder"].score == 60
    assert by_name["Sourav Pal"].absent


def test_text_files_are_kept_as_text_with_their_kind():
    d4 = day(4)
    kinds = {t.file: t for t in d4.texts}
    assert kinds["coordinator_notes.txt"].kind == TextKind.COORDINATOR_NOTE
    assert kinds["whatsapp_replies_logic_fee.txt"].kind == TextKind.WHATSAPP
    assert kinds["email_from_vendor_codenest.txt"].vendor_id == "V4"
    assert kinds["email_from_vendor_logicleap.txt"].vendor_id == "V2"
    assert next(t for t in day(3).texts if t.file == "email_from_client.txt").kind == TextKind.CLIENT_EMAIL
    assert next(t for t in day(2).texts if t.file == "email_from_trainee.txt").kind == TextKind.TRAINEE_EMAIL


def test_resend_sheet_has_the_same_identity_as_the_original():
    a = DAYS[3][1] / "skillcraft_attendance_2026-11-18.csv"
    b = DAYS[4][1] / "skillcraft_attendance_2026-11-18_RESEND.csv"
    assert content_hash(a) == content_hash(b)
    assert sheet_key(a, date(2026, 11, 18)) == sheet_key(b, date(2026, 11, 18))


def test_nov18_and_nov19_sheets_have_the_same_content_but_are_different_days():
    a = DAYS[3][1] / "skillcraft_attendance_2026-11-18.csv"
    b = DAYS[4][1] / "skillcraft_attendance_2026-11-19.csv"
    assert content_hash(a) == content_hash(b)                                   # the trap
    assert sheet_key(a, date(2026, 11, 18)) != sheet_key(b, date(2026, 11, 19))  # the fix


def test_nov19_sheet_is_still_read_when_day3_was_processed():
    seen = {h: f for f, h in day(3).file_hashes.items()}
    d4 = day(4, seen)
    assert "skillcraft_attendance_2026-11-19.csv" in [s.file for s in d4.attendance]


def test_resend_is_skipped_when_day3_was_already_processed():
    seen = {h: f for f, h in day(3).file_hashes.items()}
    d4 = day(4, seen)
    assert [r.file for r in d4.repeats] == ["skillcraft_attendance_2026-11-18_RESEND.csv"]
    assert [r.same_as for r in d4.repeats] == ["skillcraft_attendance_2026-11-18.csv"]
    assert [s.file for s in d4.attendance] == ["skillcraft_attendance_2026-11-19.csv"]


def test_without_history_the_resend_would_be_read():
    assert len(day(4).attendance) == 2          # proves the skip above comes from the hash, not luck


def test_the_same_day_loaded_twice_with_history_gives_nothing_new():
    first = day(2)
    seen = {h: f for f, h in first.file_hashes.items()}
    again = day(2, seen)
    assert not again.attendance and not again.results and not again.texts
    assert len(again.repeats) == len(first.file_hashes)


def test_unreadable_cells_are_reported_not_hidden(tmp_path):
    f = tmp_path / "day9_2026-11-30"
    f.mkdir()
    (f / "skillcraft_attendance_2026-11-30.csv").write_text(
        "sl_no,trainee_name,batch,status\n1,Aditya Roy,SC-C-46,maybe\n", encoding="utf-8")
    (f / "mystery.pdf").write_bytes(b"%PDF")
    d = load_day(f, 9, date(2026, 11, 30), vendors=VENDORS, batches=BATCHES)
    assert d.attendance[0].rows[0].present is None
    assert any("cannot read attendance value 'maybe'" in p for p in d.problems)
    assert any("mystery.pdf" in p for p in d.problems)


def test_line_endings_do_not_change_the_hash(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_bytes(b"x,y\r\n1,2\r\n")
    b.write_bytes(b"x,y\n1,2  \n\n")
    assert content_hash(a) == content_hash(b)


def test_ingest_feeds_matching_every_day_without_unmatched_names():
    for n in DAYS:
        for sheet in day(n).attendance:
            rep = match_sheet(sheet.rows, ROSTER)
            assert not rep.unmatched, (sheet.file, [u.row.mention for u in rep.unmatched])
        for sheet in day(n).results:
            for r in sheet.rows:
                assert match_name(r.mention, ROSTER, trainee_id=r.trainee_id).matched, (sheet.file, r.mention)