"""Blocked is blocked: go round anything, ask when there is no way round,
then find another way (run_building ASK_S, find_another_way, close_spot)."""
import math
from types import SimpleNamespace

import numpy as np

from cyberdog.planning.building_router import BuildingRouter
from cyberdog.sim import run_building as rb


def track(x, y, moving, r=0.25):
    return SimpleNamespace(x=x, y=y, r=r, moving=moving, walked=moving)


def test_only_somebody_walking_holds_the_dog_off():
    pose, ahead = (0.0, 0.0, 0.0), (0.5, 0.0, 0.0)
    assert rb.closing_on([track(0.5, 0.0, moving=True)], pose, ahead)
    assert not rb.closing_on([track(0.5, 0.0, moving=False)], pose, ahead)    # gone round instead
    assert not rb.closing_on([track(-0.5, 0.0, moving=True)], pose, ahead)    # behind it


def test_the_thing_in_the_way_is_the_nearest_return_ahead():
    pts = np.array([[1.8, 0.1], [0.9, -0.2], [-0.5, 0.0], [3.5, 0.0]])
    assert rb.blocked_point(pts, (0.0, 0.0, 0.0)) == (0.9, -0.2)
    # Nothing seen ahead (inside the LiDAR's minimum range): half a metre on.
    x, y = rb.blocked_point(np.empty((0, 2)), (1.0, 2.0, math.pi / 2))
    assert (round(x, 6), round(y, 6)) == (1.0, 2.5)


def test_a_closed_corridor_sends_the_trip_another_way():
    router = BuildingRouter()
    stops = [("server room", None)]
    _, legs, _ = rb.plan_stops(router, stops, start=(1, (30.0, 9.5)))
    assert legs[0].via == "lift"
    rb.close_spot(router, 1, (35.0, 9.4), 0.0)       # blocked between the dog and the lift
    _, legs, _ = rb.plan_stops(router, stops, start=(1, (30.0, 9.5)))
    assert legs[0].via == "stairs"                   # back the other way, to the stairs
    assert max(p[0] for p in legs[0].points) <= 30.0 + 0.1
    assert legs[-1].floor == 3


def test_closing_leaves_the_dog_where_it_stands_open():
    router = BuildingRouter()
    g = router.plan_grids[1]
    before = g.grid.copy()
    rb.close_spot(router, 1, (35.0, 9.4), 0.0)
    r, c = g.world_to_grid(35.0 - rb.BLOCK_HALF - 0.3, 9.4)   # where the dog stood, short of it
    assert g.grid[r, c] == before[r, c]
    r, c = g.world_to_grid(35.0, 9.4)
    assert g.grid[r, c] == 100


def test_how_far_ahead_the_thing_in_the_way_is():
    pts = np.array([[7.7, 0.3], [3.0, 1.5], [-1.0, 0.0]])    # a row of people, one off to the side
    assert rb.nearest_ahead(pts, (0.0, 0.0, 0.0)) == 7.7     # still a room away: walk on up
    assert rb.nearest_ahead(np.empty((0, 2)), (0.0, 0.0, 0.0)) == rb.INF


# The floor-3 north carton gap, the only way to the chemistry lab (HIL Q, R):
# the dog stood at DOG facing west, somebody in the gap at SPOT.
GAP_DOG, GAP_SPOT, GAP_YAW = (42.23, 9.97), (41.56, 9.77), 3.09


def test_the_floor_3_gap_is_the_only_way_to_the_chemistry_lab():
    router = BuildingRouter()
    before = router.plan_grids[3].grid.copy()
    assert rb.no_other_way(router, 3, GAP_SPOT, GAP_YAW, GAP_DOG, None,
                           [("chemistry lab", None)])
    assert (router.plan_grids[3].grid == before).all()          # asked, not closed


def test_a_corridor_with_the_stairs_beyond_is_not_the_only_way():
    # As test_a_closed_corridor_sends_the_trip_another_way: the trip, not the
    # leg to the lift, is what is asked about.
    router = BuildingRouter()
    assert not rb.no_other_way(router, 1, (35.0, 9.4), 0.0, (30.0, 9.5), None,
                               [("server room", None)])


def test_no_route_mid_trip_is_caught_not_the_end_of_the_program():
    router = BuildingRouter()
    rb.close_spot(router, 3, GAP_SPOT, GAP_YAW)
    try:
        rb.plan_stops(router, [("chemistry lab", None)], start=(3, GAP_DOG))
    except rb.NoRoute as e:
        assert isinstance(e, SystemExit)                         # still exits when planned first
    else:
        raise AssertionError("the gap closed, and still a route")


def asker(only_way):
    run = rb.Run.__new__(rb.Run)
    run.only_way, run.excused, run.trip_rest, run.said = {}, None, None, []
    run.say = run.said.append
    run.router = None
    calls = []

    def here(path, *where):
        calls.append(path)
        return run.only_way.setdefault(path, only_way)
    run.only_way_here = here
    return run, calls


def test_in_the_only_way_the_dog_stands_and_asks_longer():
    run, calls = asker(only_way=True)
    where = ("floor", "points", "pose", "goal", ())
    ask, more = int(rb.ASK_S * rb.FPS), int(rb.ONLY_WAY_S * rb.FPS)
    assert all(run.ask_in_way(over, over, where) for over in range(1, ask + more + 1))
    assert not run.ask_in_way(ask + more + 1, ask + more + 1, where)
    assert calls and set(calls) == {"ask"}
    assert run.said.count(rb.EXCUSE) == (ask + more) // int(rb.EXCUSE_S * rb.FPS) + 1


def test_with_another_way_it_asks_as_long_as_before():
    run, _ = asker(only_way=False)
    where = ("floor", "points", "pose", "goal", ())
    ask = int(rb.ASK_S * rb.FPS)
    assert run.ask_in_way(ask, ask, where)
    assert not run.ask_in_way(ask + 1, ask + 1, where)
    run, calls = asker(only_way=True)
    assert not run.ask_in_way(ask + 1, ask + 1)                  # nothing to ask about: as before
    assert not calls


def test_a_new_stand_off_is_decided_again():
    run, _ = asker(only_way=True)
    where = ("floor", "points", "pose", "goal", ())
    run.ask_in_way(int(rb.ASK_S * rb.FPS) + 1, 0, where)
    assert "ask" in run.only_way
    run.ask_in_way(1, 0, where)                                  # walked on, stopped again
    assert "ask" not in run.only_way
