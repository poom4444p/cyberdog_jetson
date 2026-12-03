"""lane.center_doors: walk lines go through doorways square and in the middle.

HIL 11-17: into the mechanical engineering lab (floor 2) the line crossed the
1.2 m door at x 39.27, 0.33 m from the east jamb, on a slant; the dog rubbed
the jamb for 0.9 s. Since the L-shaped building (#47) the lab is in the wing,
its door in the corridor's west wall (x 37.5); the cafeteria is the open hall
at the wing's end, no door. The doors of the west-end rooms (x01) sit beside the
stairwell's no-go zone, which tilted the first version's axis 17 degrees.
"""
import math

import numpy as np
import pytest

from cyberdog.mapping import lane
from cyberdog.planning.building_router import BuildingRouter

START = (45.0, 4.0)                                   # main entrance, floor 1
# name -> (floor, door centre along the wall, wall line, wall axis):
# axis "x" = the wall runs along x (main corridor), "y" = along y (the wing)
DOORS = {
    "mechanical engineering lab": (2, 26.5, 37.5, "y"),
    "room 201": (2, 3.0, 8.0, "x"),
    "room 101": (1, 3.0, 8.0, "x"),
    "room 205": (2, 27.0, 8.0, "x"),
    "office": (1, 39.0, 8.0, "x"),
    "server room": (3, 45.0, 8.0, "x"),
}


def wall_frame(p, axis):
    """(along the wall, across it) for a point, whichever way the wall runs."""
    return (p[0], p[1]) if axis == "x" else (p[1], p[0])


@pytest.fixture(scope="module")
def router():
    return BuildingRouter()


def last_leg(router, name):
    tgt = router.resolve(name, 1, START)
    floor, route = router.plan(1, START, tgt)[-1]
    return floor, route, router.walk_line(floor, route)


@pytest.mark.parametrize("name", sorted(DOORS))
def test_through_the_middle_and_square(router, name):
    floor, along, wall, axis = DOORS[name]
    f, _, (pts, _) = last_leg(router, name)
    assert f == floor
    gates = [g for g in router.gates(floor, pts)
             if abs(wall_frame(g[0], axis)[0] - along) < 1.0
             and abs(wall_frame(g[0], axis)[1] - wall) < 1.0]
    assert gates, f"no gate at the {name} door"
    for entry, exit_, u in gates:
        assert abs(wall_frame(entry, axis)[0] - along) < 0.05
        assert abs(wall_frame(exit_, axis)[0] - along) < 0.05
        assert abs(wall_frame(u, axis)[0]) < math.sin(math.radians(5))   # square


@pytest.mark.parametrize("name", ["mechanical engineering lab", "room 201"])
def test_lined_up_before_the_frame(router, name):
    # Within 0.6 m of the wall line, either side, the line is on the door's
    # axis: round_corners' arcs end before the doorway.
    _, along, wall, axis = DOORS[name]
    _, _, (pts, _) = last_leg(router, name)
    near = [q for q in (wall_frame(p, axis) for p in pts)
            if abs(q[1] - wall) < 0.6 and abs(q[0] - along) < 1.5]
    assert len(near) >= 2
    assert max(abs(q[0] - along) for q in near) < 0.05


def test_the_mechanical_engineering_lab_no_longer_crosses_by_the_jamb(router):
    _, along, wall, axis = DOORS["mechanical engineering lab"]
    _, _, (pts, _) = last_leg(router, "mechanical engineering lab")
    crossed = 0
    for a, b in zip(pts, pts[1:]):
        a, b = wall_frame(a, axis), wall_frame(b, axis)
        if (a[1] - wall) * (b[1] - wall) <= 0 and a[1] != b[1]:
            t = a[0] + (b[0] - a[0]) * (wall - a[1]) / (b[1] - a[1])
            assert abs(t - along) < 0.05                    # 11-17: 0.27 off, by the jamb
            crossed += 1
    assert crossed


def test_announcements_are_kept(router):
    for name in DOORS:
        floor, route, _ = last_leg(router, name)
        says = [[] for _ in route.polyline]
        for c in route.checkpoints:
            says[c.index] = list(c.announcements)
        pts = [(float(x), float(y)) for x, y in route.polyline]
        _, out = lane.center_doors(pts, says, router.plan_grids[floor],
                                   router.doorways(floor), router.lane_walls(floor))
        assert sorted(w for s in out for w in s) == sorted(w for s in says for w in s)


def test_no_doorway_no_change(router):
    floor = 1
    pts = [(10.0, 9.5), (20.0, 9.5), (30.0, 9.5)]           # along the corridor
    says = [["a"], [], ["b"]]
    out, out_says = lane.center_doors(pts, says, router.plan_grids[floor],
                                      router.doorways(floor), router.lane_walls(floor))
    assert out == pts and out_says == says


def test_axis_is_square_beside_the_stairwell_zone(router):
    from scipy import ndimage
    floor = 2
    g = router.plan_grids[floor]
    labels, _ = ndimage.label(router.doorways(floor))
    r, c = g.world_to_grid(3.0, 8.0)
    label = int(labels[r - 10:r + 10, c - 10:c + 10].max())
    centre, n = lane._door_axis(g, labels, router.lane_walls(floor), label)
    assert centre == pytest.approx((3.0, 8.0), abs=0.06)
    assert abs(n[0]) < math.sin(math.radians(5)) and abs(abs(n[1]) - 1) < 0.01


DOORS_OWN_SIDE = {"biology lab": (3, 33.0), "electrical engineering lab": (2, 33.0),
                  "room 106": (1, 3.0)}               # name -> (floor, door x), wall y 11
SQUARED = {"biology lab", "electrical engineering lab"}   # lane._corner_on_axis fits


def _own_side_lines(router, name):
    import cyberdog.planning.building_router as br
    tgt = router.resolve(name, 1, START)
    floor, route = router.plan(1, START, tgt)[-1]
    with_fix = router.walk_line(floor, route)
    real = br.center_doors
    br.center_doors = lambda pts, says, *a, **k: (pts, says)
    try:
        without = router.walk_line(floor, route)
    finally:
        br.center_doors = real
    door = (DOORS_OWN_SIDE[name][1], 11.0)
    near = lambda line: [p for p in line[0] if math.dist(p, door) < 2.0]
    return near(with_fix), near(without), door


@pytest.mark.parametrize("name", sorted(SQUARED))
def test_door_on_the_lanes_own_side_is_square_and_centred(router, name):
    # The lane runs ~0.7 m off the wall the door is in: no room to round a turn
    # onto the axis (DOOR_MAX_TURN), and the old slanted line (0.25-0.3 m off
    # the axis) took the dog into the EE lab's east jamb (HIL round I 0/3 clean,
    # 12-02). Now: along the lane to the axis, a corner there, straight in.
    near, without, (dx, wall_y) = _own_side_lines(router, name)
    assert near != without
    on_axis = [p for p in near if abs(p[0] - dx) < 0.01]
    assert len(on_axis) >= 3
    assert min(p[1] for p in on_axis) < wall_y - 0.4       # on the axis before the frame
    # and nothing crosses the wall's line off the axis
    for a, b in zip(near, near[1:]):
        if min(a[1], b[1]) < wall_y < max(a[1], b[1]):
            assert abs(a[0] - dx) < 0.01 and abs(b[0] - dx) < 0.01


def test_door_on_the_lanes_own_side_keeps_the_old_line_where_the_corner_does_not_fit(router):
    # room 106: from the main entrance the fallback does not fit (its line to
    # the door is not the lane's straight leg along the wall), so the line stays.
    near, without, _ = _own_side_lines(router, "room 106")
    assert near == without


def test_sharp_turn_onto_the_axis_goes_to_the_axis_first(router):
    floor = 1
    g = router.plan_grids[floor]
    # along the lane by the north wall, then up through room 106's door (3, 11)
    pts = [(8.0, 10.1), (3.0, 10.1), (3.0, 13.0)]
    says = [[], [], []]
    out, _ = lane.center_doors(pts, says, g, router.doorways(floor), router.lane_walls(floor))
    corner = out[1]
    assert abs(corner[1] - 10.1) < 1e-6 and abs(corner[0] - 3.0) < 0.05   # on the lane, at the axis
    assert all(abs(p[0] - corner[0]) < 1e-6 or abs(p[0] - 3.0) < 0.05 for p in out[1:])
    assert out[0] == pts[0] and out[-1] == pts[-1]


PINCH_X = (38.4, 39.6)         # wing corridor: vending's east face, cabinet's west face
PINCH_Y = (30.3, 31.7)         # generate_building.PINCH, the same on every floor


@pytest.mark.parametrize("name,floor", [("cafeteria", 1), ("library", 2)])
def test_through_the_middle_of_the_wing_pinch(router, name, floor):
    # 11-18: the line ran at x 39.24-39.48, 0.13 m off the cabinet: the 1.2 m
    # gap is deeper than a door (1.4 m) and was not taken for one, and the
    # selftest's cafeteria [twin-board] run stopped short there.
    tgt = router.resolve(name, floor, START, floor=floor)
    legs = router.plan(1, START, tgt)
    f, route = legs[-1]
    assert f == floor
    pts, _ = router.walk_line(f, route)
    mid = sum(PINCH_X) / 2
    inside = [p for p in pts if PINCH_Y[0] - 0.3 <= p[1] <= PINCH_Y[1] + 0.3]
    assert len(inside) >= 2
    assert max(abs(p[0] - mid) for p in inside) < 0.05
    # and straight end to end: no segment crosses the pinch on a slant
    for a, b in zip(pts, pts[1:]):
        if min(a[1], b[1]) < PINCH_Y[1] and max(a[1], b[1]) > PINCH_Y[0]:
            assert abs(a[0] - mid) < 0.05 and abs(b[0] - mid) < 0.05


def test_a_thin_wall_door_is_not_deepened(router):
    from scipy import ndimage
    floor = 2
    g = router.plan_grids[floor]
    labels, _ = ndimage.label(router.doorways(floor))
    r, c = g.world_to_grid(3.0, 8.0)
    label = int(labels[r - 10:r + 10, c - 10:c + 10].max())
    centre, n = lane._door_axis(g, labels, router.lane_walls(floor), label)
    assert lane._door_depth(g, labels, label, centre, n) <= lane.DOOR_INNER
