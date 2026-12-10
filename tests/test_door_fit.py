"""A room's door the user on the rigid handle cannot get through (run_building
DOOR_FIT_IN, door_fit, room_door_gates, door_too_narrow): the physics lab's
half-open first door, round DV 12-09."""
import math

import pytest

from cyberdog.planning.building_router import BuildingRouter
from cyberdog.sim import run_building as rb
from cyberdog.sim.scene import obstacles
from cyberdog.sim.sensing.perception import INF, LiveClearance

START = (39.0, 22.0)            # floor 3, the wing corridor south of the physics lab


@pytest.fixture(scope="module")
def floor3():
    router = BuildingRouter(allow_stairs=False)
    _, legs, _ = rb.plan_stops(router, [("physics lab", None)], start=(3, START))
    live = LiveClearance(3)
    gates = rb.room_door_gates(router.gates(3, legs[0].points), router.locations, 3,
                               live.wall_at)
    return router, gates, live


def leaf_at(x, y):
    """Metres to the physics lab's half-open leaf, as the LiDAR would find it."""
    hx, hy, length, yaw, _ = obstacles.DOOR_LEAVES[3][0]
    vx, vy = length * math.cos(math.radians(yaw)), length * math.sin(math.radians(yaw))
    t = max(0.0, min(1.0, ((x - hx) * vx + (y - hy) * vy) / (vx * vx + vy * vy)))
    return math.hypot(x - hx - t * vx, y - hy - t * vy)


def nothing(x, y):
    return INF


def test_the_physics_lab_door_is_judged(floor3):
    _, gates, _ = floor3
    assert len(gates) == 1
    entry, _, axis = gates[0]
    assert abs(entry[1] - 26.5) < 0.1 and axis[0] < -0.99      # door W1a, walking west


def test_the_half_open_door_is_too_narrow_for_the_user(floor3):
    _, gates, live = floor3
    assert rb.door_fit(*gates[0], live.wall_at, leaf_at) < 0.0


def test_the_same_door_open_fits(floor3):
    _, gates, live = floor3
    assert rb.door_fit(*gates[0], live.wall_at, nothing) >= 0.0


def test_something_beside_the_way_in_leaves_it_open(floor3):
    # A box 0.9 m off the axis inside the room: the straight way in is still there.
    _, gates, live = floor3
    entry, exit_, _ = gates[0]
    box = (exit_[0] - 0.8, entry[1] + 0.9)
    assert rb.door_fit(*gates[0], live.wall_at,
                       lambda x, y: math.dist((x, y), box)) >= 0.0


DEVELOPMENT = ["office", "room 105", "room 108", "room 110", "computer engineering lab",
               "room 204", "room 207", "mechanical engineering lab", "server room",
               "room 303", "room 306"]


def test_every_other_development_door_fits_on_the_map():
    router = BuildingRouter(allow_stairs=False)
    lives = {}
    for name in DEVELOPMENT:
        _, legs, _ = rb.plan_stops(router, [(name, None)])
        for leg in legs:
            live = lives.setdefault(leg.floor, LiveClearance(leg.floor))
            for gate in rb.room_door_gates(router.gates(leg.floor, leg.points),
                                           router.locations, leg.floor, live.wall_at):
                assert rb.door_fit(*gate, live.wall_at, nothing) >= 0.0, (name, gate[0])


def test_a_corridor_pinch_is_not_a_room_door():
    # The floor-1 wing pinch (vending | cabinet) on the way to the cafeteria,
    # with the wing trolley beyond it: gone round as before, not refused.
    router = BuildingRouter(allow_stairs=False)
    _, legs, _ = rb.plan_stops(router, [("cafeteria", None)])
    leg = legs[-1]
    gates = router.gates(leg.floor, leg.points)
    assert gates
    live = LiveClearance(leg.floor)
    assert all(g[0][1] < 29.0 or g[0][1] > 35.0
               for g in rb.room_door_gates(gates, router.locations, leg.floor, live.wall_at))


def test_closing_the_door_sends_the_dog_to_the_other_one(floor3):
    router = BuildingRouter(allow_stairs=False)
    _, _, live = floor3
    _, legs, _ = rb.plan_stops(router, [("physics lab", None)], start=(3, START))
    entry, exit_, (ux, uy) = rb.room_door_gates(router.gates(3, legs[0].points),
                                                router.locations, 3, live.wall_at)[0]
    mid = ((entry[0] + exit_[0]) / 2, (entry[1] + exit_[1]) / 2)
    rb.close_spot(router, 3, mid, math.atan2(uy, ux), rb.DOOR_FIT_SPAN)
    _, legs, _ = rb.plan_stops(router, [("physics lab", None)], start=(3, START))
    gates = rb.room_door_gates(router.gates(3, legs[0].points), router.locations, 3,
                               live.wall_at)
    assert len(gates) == 1 and abs(gates[0][0][1] - 29.5) < 0.1     # door W1b, judged too
    assert rb.door_fit(*gates[0], live.wall_at, leaf_at) >= 0.0       # the leaf is not there
    g = router.plan_grids[3]
    r, c = g.world_to_grid(39.0, 26.5)
    assert g.grid[r, c] < 100                     # the corridor in front stays open


def test_too_narrow_is_said_and_asks_for_another_way():
    run = rb.Run.__new__(rb.Run)
    run.said = []
    run.say = run.said.append
    run.robot = type("R", (), {"set_velocity": lambda self, *v: None})()
    door = ((37.85, 26.5), (37.2, 26.5), (-1.0, 0.0), -0.5, 0.65, 0.0)
    run.door_too_narrow(3, door, -0.1)
    assert run.said == ["This door is too narrow for you. Finding another way."]
    floor, mid, yaw, span = run.reroute
    assert floor == 3 and span == rb.DOOR_FIT_SPAN and abs(abs(yaw) - math.pi) < 1e-9
    assert run.gave_up[0] == "too narrow"
