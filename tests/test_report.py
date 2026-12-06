import pytest
from pathlib import Path

from relay.models import Payer, PlanStatus, Skill
from relay.report import build_status, to_markdown
from test_graph import DATA, started, COORDINATOR, ACCOUNT_LEAD  # noqa: F401  (reuses the scripted week)

pytestmark = pytest.mark.skipif(not (DATA / "updates").exists(), reason="copy the data pack into data/ first")


@pytest.fixture()
def done(tmp_path):
    r, _ = started(tmp_path)
    r.run_all()
    return r


def test_stage_counts_add_up_to_the_roster(done):
    s = build_status(done.store, done.roster)
    assert sum(s.per_stage.values()) == 20 == s.headcount
    assert s.days_done == [1, 2, 3, 4, 5] and s.live_plan_version == 1
    assert sum(s.per_track["Business"].values()) == 20 == sum(s.per_track["Computer"].values())
    assert s.per_track["Business"]["retest_due"] == 1             # Zoya: her retest was missed, no second one


def test_stuck_list_names_who_and_the_rule(done):
    s = build_status(done.store, done.roster)
    by = {t.trainee_id: t for t in s.stuck}
    assert {"T02", "T03"} <= set(by) and by["T03"].severity == "high"
    assert "no contact" in " ".join(by["T03"].reasons) and "rule:" in by["T03"].reasons[0]
    assert "drop proposed" in by["T03"].waiting_on_coordinator and "written" in by["T02"].waiting_on_coordinator
    assert by["T17"].severity == "high" and "no free retest is left" in " ".join(by["T17"].reasons)
    assert "T05" not in by                                          # Farida passed her retest: no stale alert
    assert [t.severity for t in s.stuck] == sorted((t.severity for t in s.stuck), key=["high", "warn", "info"].index)


def test_a_confirmed_drop_leaves_the_stuck_list_and_the_stage_count(done):
    done.confirm_drop("T02")
    s = build_status(done.store, done.roster)
    assert "T02" not in {t.trainee_id for t in s.stuck} and s.per_stage["Dropped"] == 1
    assert s.waiting["drops waiting for the coordinator"] == 1


def test_cost_by_payer_is_the_plan_money_and_v2_is_shown_separately(done):
    s = build_status(done.store, done.roster)
    c = s.cost_live
    assert c.by_payer == {"ABC": 40_000, "client": 80_000 + 1_500 * 17, "trainee": 0} and c.unassigned_inr == 0
    assert "17 trainees who have passed" in c.note and not c.over_abc_limit
    p = s.cost_pending
    assert p.plan_version == 2 and p.unassigned_inr == 0 and p.by_payer["trainee"] == 60_000     # as the client proposed
    assert s.pending_plan_version == 2 and "only 6 of 20" in s.pending_plan_note


def test_deciding_the_payer_moves_the_money_and_flags_the_account_lead(done):
    done.decide_payer(2, Skill.LOGIC, Payer.ABC)
    s = build_status(done.store, done.roster)
    assert s.cost_pending.by_payer["ABC"] == 100_000 and s.cost_pending.over_abc_limit


def test_markdown_has_every_section_and_no_internal_json(done):
    md = to_markdown(build_status(done.store, done.roster))
    for h in ("## Trainees per stage", "## Per training", "## Who is stuck and why", "## Who pays for what",
              "### Live plan (plan v1", "### Proposed change, not live", "## Waiting for a person"):
        assert h in md
    assert "Sourav Pal" in md and "Rs 40,000" in md and "{" not in md


def test_report_does_not_change_anything(done):
    before = ([t.model_dump_json() for t in done.store.all_trainees()], len(done.store.drafts()))
    build_status(done.store, done.roster)
    assert before == ([t.model_dump_json() for t in done.store.all_trainees()], len(done.store.drafts()))