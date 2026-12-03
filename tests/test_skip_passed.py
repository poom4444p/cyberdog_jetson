"""skip_passed: waypoints passed on the other side of something (SKIP_ARC)."""
from cyberdog.sim.control import SKIP_LAT, advance, skip_passed

# The cafeteria leg's end (floor 1, router walk_line): the route jogs east round
# the wing trolley (39.05, 33.9) and goes north into the cafeteria at x 39.8.
CAFE = [(39.00, 30.01), (39.00, 31.97), (39.00, 32.22), (39.25, 32.49), (39.34, 32.50),
        (39.58, 32.61), (39.69, 32.86), (39.83, 37.65), (39.81, 37.90), (39.02, 43.52)]
JOG = 5                                   # (39.58, 32.61): round I's stuck wp 27


def test_cafeteria_west_of_trolley_moves_past_the_jog():
    # HIL 12-02 round I, all three runs: stood here with the index on the jog.
    assert advance(JOG, 38.0, 35.3, CAFE) == JOG          # advance alone never moves on
    assert skip_passed(JOG, (38.0, 35.3), CAFE) == JOG + 2   # the segment north, beside the dog


def test_on_the_route_nothing_changes():
    assert skip_passed(JOG, (39.45, 32.55), CAFE) == JOG
    assert skip_passed(JOG + 2, (39.76, 35.0), CAFE) == JOG + 2


def test_not_behind_a_wall():
    assert skip_passed(JOG, (38.0, 35.3), CAFE, clear=lambda a, b: False) == JOG
    assert skip_passed(JOG, (38.0, 35.3), CAFE, clear=lambda a, b: True) == JOG + 2


def test_too_far_off_the_later_segment():
    x = 39.76 - SKIP_LAT - 0.2
    assert skip_passed(JOG, (x, 35.3), CAFE) == JOG


def test_only_the_route_just_ahead():
    # Beside the route's far end (> SKIP_ARC on) is not a reason to jump there.
    assert skip_passed(1, (39.3, 42.0), CAFE) == 1


def test_a_corner_still_ahead_is_not_skipped():
    # Walking west in the floor-2 corridor towards the EE lab door's corner.
    ee = [(37.30, 10.25), (33.87, 10.28), (33.62, 10.34), (33.43, 10.51),
          (33.30, 10.75), (33.25, 11.01), (33.02, 15.02)]
    for x in (36.5, 35.0, 34.2):
        assert skip_passed(1, (x, 10.28), ee) == 1


def test_ends_are_left_alone():
    assert skip_passed(0, (38.0, 35.3), CAFE) == 0
    assert skip_passed(len(CAFE) - 1, (38.0, 35.3), CAFE) == len(CAFE) - 1


def test_near_the_current_segment_is_lane_keeping_not_a_detour():
    # 0.8 m off a short jog, with the next segment closer still: no jump.
    route = [(0.0, 0.0), (5.0, 0.0), (5.0, 0.6), (10.0, 0.6)]
    assert skip_passed(2, (5.5, 1.4), route) == 2
