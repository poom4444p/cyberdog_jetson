"""The control law and the route it follows -- the parts everything shares.

These constants and helpers used to live in `run_demo.py`, and `dreaming.py`,
`run_building.py` and `record_demo.py` all reached into that script to get them
(`from run_demo import K_W, TURN_ONLY`). That made a demo entry point a library
three other modules depended on: running `run_demo.py` and importing the gains
were the same act, and the imagined rollouts in `dreaming.py` could not be read
without first working out which of `run_demo`'s two dozen lines were the
controller and which were the demo around it.

The gains matter more than the tidiness. `dreaming.py` imagines the dog driving
a candidate path, and a dream of a controller the dog does not have tells us
nothing -- so the rollouts and the live loop must read the *same* numbers. Here
they do, by construction.
"""
import math

from cyberdog.planning.building_router import BuildingRouter, NoAccessibleRoute

START_XY = (45.0, 4.0)          # main entrance, floor 1

# --- the control law -------------------------------------------------------
K_W = 2.0                       # rad/s of yaw rate per rad of heading error
TURN_ONLY = 0.8                 # above this error, pivot instead of walking
FOLLOW_D = 1.5                  # pure-pursuit lookahead along a path, metres

# --- when a waypoint or a goal counts as reached ---------------------------
ARRIVE_R = 0.15                 # waypoint reached inside this -- keep it well
                                # under half a door width (doors are 1.2 m) or the
                                # dog turns early and clips the frame
GOAL_R = 0.5
MIN_SEG = 0.3                   # metres: a waypoint nearer than this to the one
                                # before it is judged passed along a longer leg


def wrap(a):
    """An angle folded into [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def advance(i, x, y, waypoints):
    """Move to the next waypoint once we are near it or have driven past it.

    Distance alone is not enough: overshoot a waypoint by more than ARRIVE_R
    and the dog turns back for it, overshoots again, and spins forever.
    Projecting onto the segment catches the overshoot.

    But not onto a segment of a few centimetres. A* leaves jogs like that in
    a route -- floor 3 to the chemistry lab steps 10 cm north at (43.26, 10.0)
    -- and "past it" along a 10 cm step north means nothing to a dog walking
    west on a VAMOS path or round a person: it went 1.8 m by at y = 9.97, the
    route still had the jog ahead, and it pivoted back for it and forward
    again for 18 s, swinging the person on the handle through the wall and
    the cartons (Gate D, chemistry lab seed 9, --vamos: 10.2 s of D2). So the
    segment starts at the last waypoint at least MIN_SEG back.
    """
    while i < len(waypoints) - 1:
        cx, cy = waypoints[i]
        k = i - 1
        while k > 0 and math.hypot(cx - waypoints[k][0], cy - waypoints[k][1]) < MIN_SEG:
            k -= 1
        px, py = waypoints[k]
        sx, sy = cx - px, cy - py
        seg = sx * sx + sy * sy
        t = ((x - px) * sx + (y - py) * sy) / seg if seg > 1e-9 else 1.0
        if t >= 1.0 or math.hypot(cx - x, cy - y) < ARRIVE_R:
            i += 1
        else:
            break
    return i


def seg_point(p, a, b):
    """(nearest point to `p` on segment a-b, its distance from `p`)."""
    sx, sy = b[0] - a[0], b[1] - a[1]
    seg = sx * sx + sy * sy
    t = 0.0 if seg < 1e-9 else max(0.0, min(1.0, ((p[0] - a[0]) * sx + (p[1] - a[1]) * sy) / seg))
    q = (a[0] + t * sx, a[1] + t * sy)
    return q, math.dist(p, q)


# Passed on the other side. advance() only counts a waypoint passed by
# reaching it or by getting past the end of its own segment, and a detour
# round something on the route can do neither: the route went round the
# floor-1 wing trolley on its east (a jog east to x 39.6-39.8), the detour
# took the west (x 38.1), and past the trolley the dog stood at (38.0, 35.3)
# with the index still on the jog -- 3 m BEHIND it. pick_destination then took
# that waypoint as the 2-4 m goal (`off 154deg`, ALIGN), the detour led away
# from the cafeteria, and every run of round I ended "no route" (HIL 12-02).
# So: off its current segment by SKIP_OFF or more (a detour, not lane-keeping
# or a jog in the route), a later segment within SKIP_ARC of route ahead that
# the dog is beside (within SKIP_LAT) and clearly nearer to than the current
# one (SKIP_GAIN), with a clear line to it, is where the dog is now.
SKIP_OFF = 1.0                  # metres off the current segment before looking
SKIP_ARC = 3.0                  # metres of route ahead looked at
SKIP_LAT = 2.0                  # metres the dog may be off that later segment
SKIP_GAIN = 0.5                 # metres nearer to it than to the current segment


def skip_passed(i, xy, waypoints, clear=None):
    """`i`, or the waypoint ending the later segment the dog is beside (see
    SKIP_ARC). `clear(a, b)` says whether the straight line between two points
    is open floor; a later segment behind a wall is not where the dog is."""
    if i <= 0 or i >= len(waypoints) - 1:
        return i
    _, now = seg_point(xy, waypoints[i - 1], waypoints[i])
    if now < SKIP_OFF:
        return i
    best, arc = None, 0.0
    for k in range(i + 1, len(waypoints)):
        if k - 1 > i:                    # route from waypoints[i] to this segment's start
            arc += math.dist(waypoints[k - 2], waypoints[k - 1])
        if arc > SKIP_ARC:
            break
        q, d = seg_point(xy, waypoints[k - 1], waypoints[k])
        if d <= SKIP_LAT and d < now - SKIP_GAIN and (best is None or d < best[1]):
            best = (k, d, q)
    if best is None or (clear is not None and not clear(xy, best[2])):
        return i
    return best[0]


def path_target(path, xy, d=FOLLOW_D):
    """The point `d` metres along `path` to steer at -- pure pursuit's lookahead point.

    Used for the paths VAMOS proposes, which arrive as a handful of points a
    metre or two apart rather than as a waypoint list.
    """
    for p in path:
        if math.dist(p, xy) >= d:
            return p
    return path[-1]


def plan_route(destination, start_xy=START_XY, floor=1):
    """Waypoints to `destination` on this one floor.

    The single-floor scenes (floor1.xml) have no lift and no other storeys,
    so a destination elsewhere is sent to run_building.py rather than having
    its legs from different floors strung together on this one. A refusal
    (the stairs) is the sentence the user would hear, not a traceback.
    """
    router = BuildingRouter()
    try:
        target = router.resolve(destination, floor, start_xy, floor=floor)
    except NoAccessibleRoute as refusal:
        raise SystemExit(f"[voice] {refusal}")
    if target is None:
        floors = router.floors_of(destination)
        if floors:
            raise SystemExit(f"{destination} is on floor(s) {', '.join(map(str, floors))}, "
                             f"not floor {floor}; this demo drives one floor -- "
                             f"use: python -m cyberdog.sim.run_building")
        raise SystemExit(f"unknown destination: {destination}")
    legs = router.plan(floor, start_xy, target)
    if not legs:
        raise SystemExit("no route found")
    return [(float(cp.position[0]), float(cp.position[1]))
            for _, route in legs for cp in route.checkpoints]
