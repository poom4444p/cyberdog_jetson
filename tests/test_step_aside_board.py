"""Run.step_aside on go2_board: the board's LiDAR guard has the last word on
the room sideways, as in respect_board."""
import math
import types

from cyberdog.sim import run_building as rb

OPEN = 5.0


class Live:
    """Nothing near the dog in the brain's own view."""
    def static_at(self, x, y):
        return OPEN

    detected_at = wall_at = remembered_at = static_at


class Board:
    REAL_TIME = True
    GUARDED = True             # as BoardTwinRobot: step_aside reads the guard

    def __init__(self, left=1.0, right=1.0):
        self.free = {"front": OPEN, "back": math.inf, "left": left, "right": right}

    def board_clearance(self):
        return self.free

    def now(self):
        return 0.0


class Twin:
    """MujocoRobot: no guard of its own."""

    def now(self):
        return 0.0


def oncoming():
    """Walking at the dog (at the origin, facing +x), a little to its right:
    stepping left gets out of the way, stepping right walks into it."""
    return types.SimpleNamespace(moving=True, walked=True, speed=1.0,
                                 predict=lambda t: (2.0 - 1.0 * t, -0.4))


def run_with(robot):
    said = []
    run = types.SimpleNamespace(robot=robot, evading=0.0, evade={"steps": 0, "ticks": 0},
                                evade_said=(-math.inf, 0.0), say=said.append)
    run.handler_room = rb.Run.handler_room.__get__(run)
    run.side_v = rb.Run.side_v.__get__(run)
    run.step_aside = rb.Run.step_aside.__get__(run)
    return run, said


def test_board_with_room_steps_away_as_before():
    run, said = run_with(Board(left=1.0, right=1.0))
    assert run.step_aside(Live(), [oncoming()], (0.0, 0.0, 0.0)) == rb.SIDE_V
    assert said == ["Someone close. Stepping to your left."]


def test_board_with_no_room_that_way_does_not_step_there():
    # The brain sees the left open; the board sees 0.09 m (the trolley case).
    run, said = run_with(Board(left=0.09, right=1.0))
    assert run.step_aside(Live(), [oncoming()], (0.0, 0.0, 0.0)) == 0.0   # right is worse: stay
    assert said == [] and run.evading == 0.0


def test_room_the_guard_slows_into_the_deadzone_is_not_enough():
    # 0.8 m: the guard passes 0.71 of any speed, under VY_MIN even at VY_MAX.
    run, _ = run_with(Board(left=0.8, right=1.0))
    assert run.step_aside(Live(), [oncoming()], (0.0, 0.0, 0.0)) == 0.0


def test_blind_board_gets_no_step():
    board = Board()
    board.free = None
    run, said = run_with(board)
    assert run.step_aside(Live(), [oncoming()], (0.0, 0.0, 0.0)) == 0.0
    assert said == []


def test_the_twin_has_no_guard_and_steps_as_before():
    run, _ = run_with(Twin())
    assert run.step_aside(Live(), [oncoming()], (0.0, 0.0, 0.0)) == rb.SIDE_V



def test_a_flickering_step_aside_is_said_once_until_it_changes_side():
    # The track drops out for a tick and the step comes back: said once, not
    # every time (HIL 11-09 15:27: "stepping to your left" 3 times in 3 s).
    run, said = run_with(Twin())
    for _ in range(3):
        run.evading = 0.0                      # the tick it dropped out
        assert run.step_aside(Live(), [oncoming()], (0.0, 0.0, 0.0)) == rb.SIDE_V
    assert said == ["Someone close. Stepping to your left."]
    run.evade_said = (0.0, -1.0)               # had it been "right" last, a left is said
    run.evading = 0.0
    run.step_aside(Live(), [oncoming()], (0.0, 0.0, 0.0))
    assert len(said) == 2


def test_with_some_room_the_step_is_asked_faster_to_get_past_the_guard():
    run, _ = run_with(Board(left=0.9, right=1.0))
    assert run.step_aside(Live(), [oncoming()], (0.0, 0.0, 0.0)) == rb.side_step_v(0.9)
