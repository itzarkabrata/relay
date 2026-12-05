import pytest

from relay.models import Skill, Stage, TraineeState, TrackStage, TrackState
from relay.state_machine import (
    IllegalTransition, apply_derived_stage, derive_overall_stage,
    drop_trainee, move_track, plan_change_impact,
)

REQ = [Skill.COMPUTER, Skill.BUSINESS]


def make(computer=TrackStage.ENROLLED, business=TrackStage.ENROLLED) -> TraineeState:
    s = TraineeState(trainee_id="T01")
    s.tracks[Skill.COMPUTER] = TrackState(trainee_id="T01", skill=Skill.COMPUTER, stage=computer)
    s.tracks[Skill.BUSINESS] = TrackState(trainee_id="T01", skill=Skill.BUSINESS, stage=business)
    return s


def test_illegal_track_move_raises():
    track = make(computer=TrackStage.IN_TRAINING).tracks[Skill.COMPUTER]
    with pytest.raises(IllegalTransition):
        move_track(track, TrackStage.CERTIFIED)


def test_same_move_twice_is_a_noop():
    track = make().tracks[Skill.COMPUTER]
    assert move_track(track, TrackStage.IN_TRAINING).changed is True
    assert move_track(track, TrackStage.IN_TRAINING).changed is False


def test_dropped_is_final():
    track = make(computer=TrackStage.DROPPED).tracks[Skill.COMPUTER]
    with pytest.raises(IllegalTransition):
        move_track(track, TrackStage.IN_TRAINING)


def test_no_second_retest_path():
    track = make(computer=TrackStage.RETEST_DUE).tracks[Skill.COMPUTER]
    with pytest.raises(IllegalTransition):
        move_track(track, TrackStage.IN_TRAINING)


def test_certification_then_ready():
    s = make(computer=TrackStage.CERT_PENDING, business=TrackStage.TRAINING_COMPLETE)
    assert derive_overall_stage(s, REQ) == Stage.CERTIFICATION
    s.tracks[Skill.COMPUTER].stage = TrackStage.CERTIFIED
    assert derive_overall_stage(s, REQ) == Stage.READY_FOR_INTERVIEW


def test_adding_logic_pushes_a_ready_trainee_back():
    s = make(computer=TrackStage.CERTIFIED, business=TrackStage.TRAINING_COMPLETE)
    s.stage = Stage.READY_FOR_INTERVIEW
    new_req = REQ + [Skill.LOGIC]

    rows = plan_change_impact([s], REQ, new_req)
    assert rows[0].regressed is True
    assert rows[0].new_stage == Stage.IN_TRAINING

    with pytest.raises(IllegalTransition):          # not allowed without a plan change
        apply_derived_stage(s, new_req)
    apply_derived_stage(s, new_req, plan_change=True)
    assert s.stage == Stage.IN_TRAINING


def test_drop_marks_everything_and_is_repeatable():
    s = make(computer=TrackStage.IN_TRAINING, business=TrackStage.TRAINING_COMPLETE)
    s.stage = Stage.IN_TRAINING
    assert drop_trainee(s, "written notice").changed is True
    assert s.stage == Stage.DROPPED
    assert all(t.stage == TrackStage.DROPPED for t in s.tracks.values())
    assert drop_trainee(s, "written notice").changed is False