"""Run.square_up: before walking into the car, the dog turns on the spot until
it faces straight in. A board lags the scripted pivot (HIL smoke 12-09: set
off 0.4-0.6 rad off straight, its user trailed the slant 0.2 m south)."""
import math
import types

from cyberdog.sim import run_building as rb


class LaggyBoard:
    CONTROL_DT = 0.05

    def __init__(self, yaw):
        self.pose = [45.0, 9.85, yaw]
        self.placed = []

    def get_pose(self):
        return tuple(self.pose)

    def place(self, xy, yaw, z=None):
        self.placed.append((tuple(xy), yaw))
        self.pose[2] += max(-0.02, min(0.02, rb.wrap(yaw - self.pose[2])))   # 0.4 rad/s


def run_with(robot):
    run = types.SimpleNamespace(robot=robot, handle_wait=lambda: None,
                                step_crowd=lambda: None, frame=lambda: None)
    run.square_up = rb.Run.square_up.__get__(run)
    return run


def test_it_turns_until_straight_and_stays_on_the_spot():
    robot = LaggyBoard(0.5)
    run_with(robot).square_up(0.0, 0.35)
    assert abs(robot.pose[2]) <= rb.SQUARE_TOL
    assert all(xy == (45.0, 9.85) for xy, _ in robot.placed)


def test_already_straight_it_does_nothing():
    robot = LaggyBoard(0.01)
    run_with(robot).square_up(0.0, 0.35)
    assert robot.placed == []


def test_it_gives_up_after_square_s():
    robot = LaggyBoard(math.pi - 0.1)
    robot.place = lambda xy, yaw, z=None: None                # never turns
    run_with(robot).square_up(0.0, 0.35)                      # returns, does not hang
