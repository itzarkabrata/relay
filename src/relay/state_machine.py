"""
state_machine.py - who is allowed to move where.

Two levels, because a trainee can be in several trainings at once:

  1. TRACK stage  (one per trainee per skill: Computer / Business / Logic)
     This is what the daily runner actually moves.
  2. OVERALL stage (one per trainee: Enrolled ... Onboarded)
     For the pre-interview part this is DERIVED from the track stages, so it
     can never disagree with them. When the client adds a new required
     training (Logic), a trainee who was "Ready for interview" correctly
     falls back to "In training".

This is plain code on purpose: the LLM never decides a transition.
Moving to the state you are already in is a harmless no-op. That is what makes
"feed the same day in twice -> nothing changes" safe.
"""
from collections.abc import Iterable

from pydantic import BaseModel

from .models import Skill, Stage, TraineeState, TrackStage, TrackState


class IllegalTransition(ValueError):
    """Raised when something tries to move a trainee along a path that is not allowed."""


class TransitionResult(BaseModel):
    changed: bool
    from_state: str
    to_state: str
    note: str = ""


class ImpactRow(BaseModel):
    """One line of the 'what does the plan change do to this trainee' report."""
    trainee_id: str
    old_stage: Stage
    new_stage: Stage
    added_tracks: list[Skill]
    regressed: bool
    note: str


# ----------------------------------------------------------------------------
# 1. TRACK level: allowed transitions
# ----------------------------------------------------------------------------
TS = TrackStage

TRACK_TRANSITIONS: dict[TrackStage, frozenset[TrackStage]] = {
    TS.ENROLLED: frozenset({TS.IN_TRAINING, TS.DROPPED}),
    # fail (or miss with a valid reason) -> retest_due; pass -> complete,
    # or straight to cert_pending when the plan needs a certification
    TS.IN_TRAINING: frozenset(
        {TS.RETEST_DUE, TS.TRAINING_COMPLETE, TS.CERT_PENDING, TS.DROPPED}
    ),
    # NOTE: there is deliberately NO retest_due -> retest_due. A second retest
    # is not allowed, so it can only be approved by a human outside this table.
    TS.RETEST_DUE: frozenset(
        {TS.TRAINING_COMPLETE, TS.CERT_PENDING, TS.NOT_CLEARED, TS.DROPPED}
    ),
    TS.TRAINING_COMPLETE: frozenset({TS.DROPPED}),
    TS.CERT_PENDING: frozenset({TS.CERTIFIED, TS.NOT_CLEARED, TS.DROPPED}),
    TS.CERTIFIED: frozenset({TS.DROPPED}),
    TS.NOT_CLEARED: frozenset(),   # final
    TS.DROPPED: frozenset(),       # final
}

FINAL_TRACK_STAGES = frozenset({TS.NOT_CLEARED, TS.DROPPED})
TEST_PASSED_STAGES = frozenset({TS.TRAINING_COMPLETE, TS.CERT_PENDING, TS.CERTIFIED})


def after_test_pass_target(certification_required: bool) -> TrackStage:
    """Where a track goes when the trainee passes its test."""
    return TS.CERT_PENDING if certification_required else TS.TRAINING_COMPLETE


def move_track(track: TrackState, to: TrackStage, *, reason: str = "") -> TransitionResult:
    """Move one track. Same state = no-op. Not allowed = IllegalTransition."""
    frm = track.stage
    if frm == to:
        return TransitionResult(
            changed=False, from_state=frm.value, to_state=to.value,
            note="already in this state (no change)",
        )
    if to not in TRACK_TRANSITIONS[frm]:
        allowed = ", ".join(sorted(t.value for t in TRACK_TRANSITIONS[frm])) or "none (final state)"
        raise IllegalTransition(
            f"{track.skill.value} track of {track.trainee_id}: "
            f"{frm.value} -> {to.value} is not allowed. Allowed from {frm.value}: {allowed}"
        )
    track.stage = to
    return TransitionResult(changed=True, from_state=frm.value, to_state=to.value, note=reason)


def ensure_track(state: TraineeState, skill: Skill) -> TrackState:
    """Create the track (Enrolled) if the trainee does not have it yet, e.g. Logic on day 3."""
    if skill not in state.tracks:
        state.tracks[skill] = TrackState(trainee_id=state.trainee_id, skill=skill)
    return state.tracks[skill]


# ----------------------------------------------------------------------------
# 2. OVERALL level: allowed transitions
# ----------------------------------------------------------------------------
S = Stage

_PRE_INTERVIEW = [
    S.ENROLLED, S.IN_TRAINING, S.TRAINING_COMPLETE, S.CERTIFICATION, S.READY_FOR_INTERVIEW,
]

# Before the interview: forward only (several steps at once is fine because the
# stage is derived from the tracks), or out via Dropped / Not cleared.
STAGE_TRANSITIONS: dict[Stage, frozenset[Stage]] = {
    s: frozenset(_PRE_INTERVIEW[i + 1:]) | {S.DROPPED, S.NOT_CLEARED}
    for i, s in enumerate(_PRE_INTERVIEW)
}
STAGE_TRANSITIONS[S.READY_FOR_INTERVIEW] = frozenset({S.INTERVIEWED, S.DROPPED})
STAGE_TRANSITIONS.update({
    S.INTERVIEWED: frozenset({S.SHORTLISTED, S.DROPPED}),
    S.SHORTLISTED: frozenset({S.OFFERED, S.DROPPED}),
    S.OFFERED: frozenset({S.ONBOARDED, S.DROPPED}),
    S.ONBOARDED: frozenset(),
    S.DROPPED: frozenset(),
    S.NOT_CLEARED: frozenset(),
})

# Going backwards is only legal when a plan change adds a new required training.
_REGRESSABLE_FROM = frozenset({S.TRAINING_COMPLETE, S.CERTIFICATION, S.READY_FOR_INTERVIEW})

_RANK: dict[Stage, int] = {
    S.ENROLLED: 0, S.IN_TRAINING: 1, S.TRAINING_COMPLETE: 2, S.CERTIFICATION: 3,
    S.READY_FOR_INTERVIEW: 4, S.INTERVIEWED: 5, S.SHORTLISTED: 6, S.OFFERED: 7,
    S.ONBOARDED: 8,
}


def derive_overall_stage(state: TraineeState, required: Iterable[Skill]) -> Stage:
    """
    Work out the overall stage from the track stages. Pure: changes nothing.

    Ready for interview = every required track has passed its test AND no
    certification is still pending. A required track the trainee does not have
    yet (Logic, just added) counts as Enrolled.
    """
    if state.stage in (S.DROPPED, S.NOT_CLEARED) or state.stage not in _PRE_INTERVIEW:
        return state.stage

    required = list(required)
    if not required:
        return state.stage

    stages = [
        state.tracks[skill].stage if skill in state.tracks else TS.ENROLLED
        for skill in required
    ]

    if any(t == TS.DROPPED for t in stages):
        return S.DROPPED
    if any(t == TS.NOT_CLEARED for t in stages):
        return S.NOT_CLEARED
    if all(t in TEST_PASSED_STAGES for t in stages):
        if any(t == TS.CERT_PENDING for t in stages):
            return S.CERTIFICATION
        return S.READY_FOR_INTERVIEW
    if all(t == TS.ENROLLED for t in stages):
        return S.ENROLLED
    return S.IN_TRAINING


def move_overall(state: TraineeState, to: Stage, *, plan_change: bool = False) -> TransitionResult:
    """Move the overall stage. Same state = no-op. Not allowed = IllegalTransition."""
    frm = state.stage
    if frm == to:
        return TransitionResult(
            changed=False, from_state=frm.value, to_state=to.value,
            note="already in this stage (no change)",
        )
    allowed = set(STAGE_TRANSITIONS[frm])
    if plan_change and frm in _REGRESSABLE_FROM:
        allowed.add(S.IN_TRAINING)
    if to not in allowed:
        raise IllegalTransition(
            f"{state.trainee_id}: {frm.value} -> {to.value} is not allowed. "
            f"Allowed from {frm.value}: {', '.join(sorted(x.value for x in allowed)) or 'none (final state)'}"
        )
    state.stage = to
    note = "plan change: a new training is required" if to == S.IN_TRAINING and plan_change else ""
    return TransitionResult(changed=True, from_state=frm.value, to_state=to.value, note=note)


def apply_derived_stage(
    state: TraineeState, required: Iterable[Skill], *, plan_change: bool = False
) -> TransitionResult:
    """Recompute the overall stage from the tracks and move to it (if that is legal)."""
    return move_overall(state, derive_overall_stage(state, required), plan_change=plan_change)


def drop_trainee(state: TraineeState, reason: str) -> TransitionResult:
    """
    Mark a trainee Dropped everywhere. The graph must only call this AFTER a
    human has confirmed the drop (handbook: the coordinator confirms every drop).
    """
    if state.stage == S.DROPPED:
        return TransitionResult(
            changed=False, from_state=S.DROPPED.value, to_state=S.DROPPED.value,
            note="already dropped (no change)",
        )
    result = move_overall(state, S.DROPPED)      # raises first, so nothing is half-changed
    for track in state.tracks.values():
        if track.stage not in FINAL_TRACK_STAGES:
            move_track(track, TS.DROPPED, reason=reason)
    state.drop_reason = reason
    state.drop_proposed = False
    result.note = reason
    return result


# ----------------------------------------------------------------------------
# 3. Plan change impact (day 3: the client adds Logic)
# ----------------------------------------------------------------------------
def plan_change_impact(
    states: Iterable[TraineeState],
    old_required: Iterable[Skill],
    new_required: Iterable[Skill],
) -> list[ImpactRow]:
    """Show what a new plan version does to every active trainee. Changes nothing."""
    old_list, new_list = list(old_required), list(new_required)
    added = [s for s in new_list if s not in old_list]
    rows: list[ImpactRow] = []
    for st in states:
        if st.stage in (S.DROPPED, S.NOT_CLEARED):
            continue
        old = derive_overall_stage(st, old_list)
        new = derive_overall_stage(st, new_list)
        regressed = old in _RANK and new in _RANK and _RANK[new] < _RANK[old]
        if old == new:
            note = "no change"
        else:
            waiting = ", ".join(s.value for s in added)
            note = f"{old.value} -> {new.value}; now also waiting on: {waiting}"
        rows.append(ImpactRow(
            trainee_id=st.trainee_id, old_stage=old, new_stage=new,
            added_tracks=added, regressed=regressed, note=note,
        ))
    return rows