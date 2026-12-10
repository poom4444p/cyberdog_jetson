"""Run.exit_spot: out of the lift, where to stand and which way to turn before
the leg on takes over. A corner is turned standing, where the person on the
handle has room to come round; a way straight on is walked as before."""
import math
import types

from cyberdog.planning.building_router import BuildingRouter
from cyberdog.sim import run_building as rb
from cyberdog.sim.scene import lift


def run_and_leg(place, start=(1, (20.92, 9.5))):
    router = BuildingRouter(allow_stairs=False, lift_in_service=True)
    run = types.SimpleNamespace(router=router, live={}, funnel=rb.Run.funnel)
    for name in ("handler_room", "exit_spot", "clearance"):
        setattr(run, name, getattr(rb.Run, name).__get__(run))
    stops = rb.resolve_stops(router, place, use_nlu=False, guessed=[])
    legs = [o for o in rb.plan_stops(router, stops, start=start) if isinstance(o, list)][0]
    return run, legs[-1]


def test_server_room_turns_left_standing_in_front_of_its_door():
    # Its door is 1.1 m south of the waiting point: out of the car facing west,
    # the dog used to walk up to 1.5 m west before it could turn (HIL 11-09).
    run, leg = run_and_leg("server room")
    (x, y), heading = run.exit_spot(leg.floor, leg.points)
    assert abs(heading - (-math.pi / 2)) < 0.05                 # south, into the door
    assert abs(x - lift.WAIT_XY[0]) < 0.05 and y < lift.WAIT_XY[1]   # on its axis, nearer
    live = run.clearance(leg.floor)
    turn = rb.wrap(heading - math.pi)
    room = min(run.handler_room(live, x, y, math.pi + turn * k / 8) for k in range(9))
    assert room >= rb.HANDLER_ROOM


def test_straight_on_is_walked_from_the_waiting_point():
    run, leg = run_and_leg("room 301")
    assert run.exit_spot(leg.floor, leg.points) == (lift.WAIT_XY, math.pi)


def test_nothing_onward_is_the_old_exit():
    run, _ = run_and_leg("room 301")
    assert run.exit_spot(3, None) == (lift.WAIT_XY, math.pi)


class Walker:
    """A track as the tracker gives it: where, how fast, how wide."""

    def __init__(self, x, y, vx, vy, r=0.25, moving=True):
        self.x, self.y, self.vx, self.vy, self.r, self.moving = x, y, vx, vy, r, moving

    def predict(self, t):
        return (self.x + self.vx * t, self.y + self.vy * t)


# HIL 11-17 12:29, floor 3: the dog out of the car, turned south for the
# server room, its user in the doorway behind it; somebody walking east 1.9 m
# off on its right. It stopped there for them.
DOG, SOUTH = (45.01, 9.19), -math.pi / 2
CROSSER = Walker(43.14, 8.51, 0.73, 0.0)


def test_somebody_walking_past_off_to_the_side_is_not_right_in_front():
    assert not rb.right_in_front(DOG, SOUTH, CROSSER)


def test_somebody_in_the_lane_ahead_is_right_in_front():
    assert rb.right_in_front(DOG, SOUTH, Walker(45.1, 8.2, 0.0, 0.0))
    # ...or walking into it within EXIT_SEE_T
    assert rb.right_in_front(DOG, SOUTH, Walker(44.0, 8.4, 0.9, 0.0))


def test_behind_or_beside_is_not_right_in_front():
    assert not rb.right_in_front(DOG, SOUTH, Walker(45.0, 10.0, 0.0, 0.0))   # behind
    assert not rb.right_in_front(DOG, SOUTH, Walker(44.0, 9.2, 0.0, 0.0))    # beside


def way_out():
    x0, y0 = lift.WAIT_XY
    return [lift.WAIT_XY] + [(x0, y0 - d) for d in (0.6, 1.2, rb.EXIT_CLEAR_M)]


def test_the_car_waits_for_somebody_about_to_cross_the_way_out():
    assert rb.crossing_exit(CROSSER, way_out())


def test_the_car_does_not_wait_for_somebody_walking_away_or_standing():
    x0, y0 = lift.WAIT_XY
    assert not rb.crossing_exit(Walker(x0 - 3.0, y0 - 1.0, -0.8, 0.0), way_out())
    assert not rb.crossing_exit(Walker(x0 - 1.0, y0, 0.0, 0.0, moving=False), way_out())


def test_a_corner_is_turned_where_a_board_stopping_short_still_has_room():
    # HIL smoke 12-09, room 204: out at (44.12, 9.2), the spot was at the edge
    # of HANDLER_ROOM, the board turned ~0.12 m short of it and swung its user
    # into the corridor's south wall. Room from GLIDE_TOL_M short of it too.
    for place in ("room 204", "room 303"):
        run, leg = run_and_leg(place)
        base = (44.12, 9.2)
        (x, y), heading = run.exit_spot(leg.floor, leg.points, base=base)
        live = run.clearance(leg.floor)
        turn = rb.wrap(heading - math.pi)
        d = math.dist((x, y), base)
        if d < 1e-9:                     # turned where it stands, or not at all
            assert min(run.handler_room(live, x, y, math.pi + turn * k / 8)
                       for k in range(9)) >= rb.HANDLER_ROOM
            continue
        sx = base[0] + (x - base[0]) * max(d - rb.GLIDE_TOL_M, 0) / d
        sy = base[1] + (y - base[1]) * max(d - rb.GLIDE_TOL_M, 0) / d
        for px, py in ((x, y), (sx, sy)):
            assert min(run.handler_room(live, px, py, math.pi + turn * k / 8)
                       for k in range(9)) >= rb.HANDLER_ROOM


def test_out_past_the_first_checkpoints_the_leg_is_picked_up_ahead():
    # HIL smoke 12-09, room 303: out at (44.1, 9.3), the leg's next checkpoint
    # (44.4, 9.9) was behind it; it turned north 90 deg and back west again.
    run, leg = run_and_leg("room 303")
    base = (44.12, 9.27)
    pts, says = rb.lift_pickup(leg.points, leg.says, base)
    assert pts[0] == base and len(says) == len(pts)
    assert all(math.dist(p, base) >= 0.8 for p in pts[1:2])
    assert pts[-1] == tuple(leg.points[-1]) or list(pts[-1]) == list(leg.points[-1])
    (x, y), heading = run.exit_spot(leg.floor, leg.points, base=base)
    assert (x, y) == base and abs(rb.wrap(heading - math.pi)) < 1e-9   # straight on, west


def test_a_leg_already_ahead_is_left_as_it_is():
    run, leg = run_and_leg("server room")              # its door: 0.9 m on, south
    assert rb.lift_pickup(leg.points, leg.says, (44.12, 9.27)) == (leg.points, leg.says)
