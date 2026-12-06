from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from relay.db import Store
from relay.models import MessageStatus, PlanStatus, Stage
from test_graph import DATA, started

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (DATA / "updates").exists() or not (ROOT / "app.py").exists(),
                                reason="needs the data pack and app.py")


def open_app(monkeypatch, db: Path) -> AppTest:
    monkeypatch.setenv("DB_PATH", str(db))
    monkeypatch.setenv("LLM_PROVIDER", "off")
    monkeypatch.setenv("TRACE_PATH", str(db.parent / "trace.jsonl"))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    return at.run()


@pytest.fixture()
def week_db(tmp_path):
    r, _ = started(tmp_path)
    r.run_all()
    r.store.conn.close()
    return tmp_path / "t.db"


def test_the_screen_opens_on_an_empty_project(monkeypatch, tmp_path):
    at = open_app(monkeypatch, tmp_path / "new.db")
    assert not at.exception
    assert any("No plan yet" in m.value for m in at.markdown)
    assert [b.label for b in at.button if b.label == "Draft the plan"] == ["Draft the plan"]


def test_every_tab_renders_after_the_week(monkeypatch, week_db):
    at = open_app(monkeypatch, week_db)
    assert not at.exception and len(at.tabs) == 6
    labels = [b.label for b in at.button]
    assert any(label.startswith("Approve") for label in labels)           # messages are waiting for approval
    assert "Confirm drop" in labels and "Do not drop" in labels            # Riya and Sourav are waiting for Neha


def test_approving_a_message_moves_it_and_it_can_then_be_sent_once(monkeypatch, week_db):
    at = open_app(monkeypatch, week_db)
    first = next(b for b in at.button if b.key and b.key.startswith("a") and b.label == "Approve")
    draft_id = first.key[1:]
    first.click().run()
    assert not at.exception
    store = Store(week_db)
    assert store.get_draft(draft_id).status == MessageStatus.APPROVED
    at.button(key=f"s{draft_id}").click().run()
    assert Store(week_db).get_draft(draft_id).status == MessageStatus.SENT


def test_confirming_a_drop_in_the_screen_drops_only_that_trainee(monkeypatch, week_db):
    at = open_app(monkeypatch, week_db)
    at.button(key="cdT02").click().run()
    s = {t.trainee_id: t for t in Store(week_db).all_trainees()}
    assert s["T02"].stage == Stage.DROPPED and s["T03"].stage != Stage.DROPPED and s["T03"].drop_proposed


def test_the_coordinator_is_refused_on_a_plan_over_the_abc_limit_and_the_account_lead_is_not(monkeypatch, week_db):
    at = open_app(monkeypatch, week_db)
    at.selectbox(key="ps2").set_value("Logic")
    at.selectbox(key="pp2").set_value("ABC")
    at.button(key="pb2").click().run()
    assert Store(week_db).get_plan("NL-01", 2).status == PlanStatus.AWAITING_APPROVAL
    at.button(key="ap2").click().run()                                       # acting as coordinator
    assert any("STOPPED" in e.value and "account lead" in e.value for e in at.error)
    assert Store(week_db).live_plan("NL-01").version == 1
    at.sidebar.radio[0].set_value("account_lead").run()
    at.button(key="ap2").click().run()
    assert Store(week_db).live_plan("NL-01").version == 2


def test_running_a_day_without_a_live_plan_asks_for_a_plan_first(monkeypatch, tmp_path):
    at = open_app(monkeypatch, tmp_path / "x.db")
    assert any("Approve a plan first" in w.value for w in at.warning)