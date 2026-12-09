"""The lift at the east end of the corridor -- how this robot changes floors.

Stairs are a hazard it refuses (see stairs.py and the Behavior Layer's stop
zone); everything vertical happens here. build_scene.py draws the shaft and
the car, run_building.py rides them, and both read this module so the car
cannot stop at a height the scene has no opening at.

Layout. The shaft is the east dead-end of the corridor, hard against the
building's east wall, with its west face open as the doorway. Its footprint is
cut out of every upper slab, so the car -- and the dog standing in it -- passes
from storey to storey instead of into a ceiling. The stairwell is at the
opposite, west end: a route that heads the wrong way is wrong on sight.
"""
import json
import os

from cyberdog.paths import BUILDING_DIR
from cyberdog.sim.scene.levels import SLAB_THICK, floor_z

# Car footprint (x0, x1, y0, y1). Inside the corridor band (walls at y=8 and
# y=11) with room to spare around a 0.25 m robot radius, and running east to
# the outer wall, which doubles as the back of the shaft.
CAR = (45.6, 47.9, 8.6, 10.4)
CAR_H = 2.0                     # inside height, matching the corridor walls
WALL_T = 0.1
PLATE_T = 0.06                  # the car floor the dog stands on

RIDE_V = 0.6                    # m/s vertical -- slower than corridor pace

# Where the dog waits and rides: "elevator" in locations.json, the same point
# on every floor. Read from the map rather than repeated here, because a car
# drawn in one place and boarded from another is a dog stepping into a shaft.
with open(os.path.join(BUILDING_DIR, "locations.json"), encoding="utf-8") as _f:
    _entries = json.load(_f)["elevator"]
LIFT_XY = tuple(_entries[0]["xy"])
FLOORS_SERVED = sorted(e["floor"] for e in _entries)

_x0, _x1, _y0, _y1 = CAR
assert _x0 < LIFT_XY[0] < _x1 and _y0 < LIFT_XY[1] < _y1, \
    f"the elevator point {LIFT_XY} in locations.json is outside the car {CAR}"

# Where the dog stops and the handover happens: on the car's centre line, this
# far west of the open face. LIFT_XY is *inside* the car, so a corridor leg
# planned to it drives the dog into the shaft before anyone has been asked to
# call the lift -- and with run_building's GOAL_R of 0.5 m it stopped half a
# metre in. The last couple of metres are scripted instead (run_building.glide),
# after the person has pressed the button, and the same point is where the dog
# steps back out to.
#
# The distance is short on purpose. Every route into this corridor comes up
# through the doorway at x=45 and turns east, so a standoff further west than
# that is *behind* the dog when it arrives: it veered across the corridor away
# from the lift, stopped, and turned back through 113 degrees to walk in. At
# 0.6 m the waiting point sits on the line the dog is already walking, one
# stride short of the doors. run_building holds lift legs to a tighter arrival
# radius (LIFT_GOAL_R) than an ordinary destination so that the slop in
# "arrived" still cannot put it in the doorway.
STANDOFF = 0.6
WAIT_XY = (CAR[0] - STANDOFF, LIFT_XY[1])

assert not (_x0 <= WAIT_XY[0] <= _x1 and _y0 <= WAIT_XY[1] <= _y1), \
    f"the lift waiting point {WAIT_XY} is inside the car {CAR}"


# Boarding with the person on the handle. The car is 1.8 m wide; a dog that
# pivots on the spot with them 1.1 m behind on a rigid handle swings them
# round a 1.35 m circle, into the car's side walls every time (HIL baseline
# 12-08: every floor-2/3 route, ~2.5 s against lift_s), and stopping on the
# car's centre line left them standing in the open face while the car moved.
# So the team boards the way guide-dog users turn in a lift: the dog walks in
# on a line left of the centre (as it enters) and stops BOARD_FRONT short of
# the back wall, so its user stands wholly inside the car, USER_WALL off the
# left wall; the user turns to their right on the spot, keeping hold of the
# handle, and the dog walks round in front of them -- a quarter of an oval --
# and ends beside them, on their left, facing the doors. Nobody is swung.
BOARD_FRONT = 0.40              # m, the dog's nose to the back wall when it stops
DOG_HALF_L = 0.35               # m, trunk centre to nose (crowd.DOG_R)
HANDLE_L = 1.1                  # m, the dog's centre to its user's (run_building.HANDLER_BEHIND)
USER_R = 0.25                   # m, half the user's shoulder width (run_building.HANDLER_R)
USER_WALL = 0.30                # m, the user's shoulder to the left wall (the dog's rear swings to 0.20 of it pivoting)
TURN_SIDE = 0.80                # m, the user's centre to the dog's, across, once turned.
                                # 0.70 left 0.29 m between the trunk and their shoulder
                                # on paper and touched on HIL (board lag ~0.1 m, 12-08)
TURN_BACK = 0.10                # m the dog ends nearer the doors than its user
DOG_HALF_W = 0.155              # m, the trunk's half width
END_WALL = 0.30                 # m, the trunk's side to the right wall once turned
OUT_CLEAR = 0.15                # m the user's shoulder is west of the car before the dog turns
OUT_MAX = 2.5                   # m walked straight out at most, waiting for that
BOARD_XY = (CAR[1] - BOARD_FRONT - DOG_HALF_L, CAR[3] - USER_WALL - USER_R)
USER_XY = (BOARD_XY[0] - HANDLE_L, BOARD_XY[1])


def in_car(xy, r=0.0):
    """(x, y) in the car's footprint; with r, a disc of radius r wholly in it."""
    return CAR[0] + r <= xy[0] <= CAR[1] - r and CAR[2] + r <= xy[1] <= CAR[3] - r


def follow(user, dog_xy, dog_yaw):
    """Where the person on the handle is in and by the car: the rule go2_world
    scores them by (score.Score.user_at). None outside it: the rigid handle,
    HANDLE_L behind along the heading. From the moment the dog's centre is in
    the car they stand where they are unless the dog is more than HANDLE_L
    away, and are then drawn along the handle to it -- they turn on the spot
    while the dog walks round them. Back to None (rigid) once both are out of
    the car and the follower is within 0.2 m of the rigid handle's point."""
    import math
    x, y = dog_xy
    rigid = (x - HANDLE_L * math.cos(dog_yaw), y - HANDLE_L * math.sin(dog_yaw))
    if user is None:
        if not in_car(dog_xy):
            return None
        user = rigid
    ux, uy = user
    d = math.hypot(x - ux, y - uy)
    if d > HANDLE_L:
        ux, uy = x + (ux - x) * HANDLE_L / d, y + (uy - y) * HANDLE_L / d
    if (not in_car(dog_xy) and not in_car((ux, uy), -USER_R)
            and math.hypot(ux - rigid[0], uy - rigid[1]) <= 0.2):
        return None
    return ux, uy


def turned_xy(user):
    """Where the dog ends its turn: beside `user`, on their left facing the
    doors, TURN_BACK nearer the doors than them, across in the middle of the
    room between the right-hand wall and their shoulder -- equal margin both
    sides for a board that stops ~0.15 m off -- but no further from them than
    TURN_SIDE, and never nearer that wall than END_WALL."""
    mid = (CAR[2] + user[1] - USER_R) / 2
    return (user[0] + TURN_BACK, max(mid, user[1] - TURN_SIDE, CAR[2] + DOG_HALF_W + END_WALL))


TURNED_XY = turned_xy(USER_XY)


def turn_path(start=BOARD_XY, user=USER_XY, n=24):
    """[(x, y, yaw)] from `start` (the dog, facing in: east) to turned_xy(user)
    facing the doors (west): a quarter of an oval round the front of the user,
    clockwise, the dog's heading along it. Planned round where the user is,
    not where they were meant to be: the dog stops a little short on a board
    and its user follows the line it walked in on."""
    import math
    end = turned_xy(user)
    cx, cy = end[0], start[1]
    a, b = start[0] - end[0], start[1] - end[1]
    out = []
    for k in range(n + 1):
        phi = -math.pi / 2 * k / n
        out.append((cx + a * math.cos(phi), cy + b * math.sin(phi),
                    math.atan2(-b * math.cos(phi), a * math.sin(phi))))
    return out


# Closed loop on the gap: after the turn, and again after the ride (a board
# drifts ~0.1 m standing), the dog's trunk is measured against where its user
# is (follow) and steps sideways away from them when the gap is under GAP_MIN.
# Round 2 of the HIL smoke (12-08) ended the turn 0.15 m short and drifted on
# the ride to 0.40 m centre to centre: its flank on their body for ~2 s.
GAP_MIN = 0.10                  # m, the trunk to the user's shoulder, at least
GAP_AIM = 0.15                  # m, what a side step aims for
STEP_WALL = 0.15                # m, the trunk's side to the car wall a side step keeps


def user_gap(dog_xy, dog_yaw, user):
    """m between the dog's trunk (a box along its heading) and its user's
    shoulder (a disc of USER_R); negative is overlap."""
    import math
    c, s = math.cos(dog_yaw), math.sin(dog_yaw)
    dx, dy = user[0] - dog_xy[0], user[1] - dog_xy[1]
    fx, fy = dx * c + dy * s, -dx * s + dy * c
    return math.hypot(max(abs(fx) - DOG_HALF_L, 0), max(abs(fy) - DOG_HALF_W, 0)) - USER_R


def side_step(dog_xy, dog_yaw, user, step=0.01):
    """Where the dog steps to, across the car (y) away from `user`, for a gap
    of GAP_AIM -- but no nearer a side wall than STEP_WALL. dog_xy when the
    gap is already GAP_MIN or more."""
    x, y = dog_xy
    if user_gap(dog_xy, dog_yaw, user) >= GAP_MIN:
        return dog_xy
    away = -1.0 if y <= user[1] else 1.0
    lo, hi = CAR[2] + DOG_HALF_W + STEP_WALL, CAR[3] - DOG_HALF_W - STEP_WALL
    while user_gap((x, y), dog_yaw, user) < GAP_AIM and lo < y + away * step < hi:
        y += away * step
    return (x, y)


def walk_out(dog_xy, dog_yaw, user, step=0.05):
    """Where the dog has walked to, straight out (west) from dog_xy, once the
    person on the handle is out of the car (user_out) -- OUT_MAX at most.
    Worked out before it moves, so the way out can be watched for people
    first (run_building.exit_wait): the scripted walk does not look."""
    import math
    x, y = dog_xy
    walked = 0.0
    while not user_out(user) and walked < OUT_MAX:
        x -= step
        walked += step
        user = follow(user, (x, y), math.pi)
    return (x, y)


def user_out(user):
    """Is the person on the handle out of the car, OUT_CLEAR past its open face?
    Only then may the dog turn: turning with them still in the doorway draws
    them across the corner of the shaft wall (HIL smoke 12-08, server room)."""
    return user is None or user[0] + USER_R <= CAR[0] - OUT_CLEAR


def in_doorway(xy):
    """Is this point in the car, or in the mouth of the shaft outside it?

    Everything east of the waiting point, within the car's own width. A route
    checkpoint here is one the dog should not walk to under its own controller:
    it is either in the car or on the last stride into it.
    """
    return xy[0] > WAIT_XY[0] and _y0 < xy[1] < _y1


def hole(n):
    """(x0, x1, y0, y1) opening in floor n's slab, or None if it has none.

    The car's own footprint: floor 1 stands on the ground, every floor above
    it has to let the car through.
    """
    return None if n <= 1 else CAR


# The shaft's two side walls, (x0, x1, y0, y1), on every floor. Not in the
# occupancy grid -- the scene draws them on top of it -- so the clearance field
# adds them itself (sim/clearance.py): they stand 0.5 m into floor the grid
# calls open, and the person on the handle was swung into the south one's
# corner on the way out of the floor-1 entrance.
SHAFT_WALLS = {
    "lift_s": (CAR[0] - WALL_T, CAR[1], CAR[2] - WALL_T, CAR[2]),
    "lift_n": (CAR[0] - WALL_T, CAR[1], CAR[3], CAR[3] + WALL_T),
}


def shaft_geoms(floors):
    """The three fixed walls of the shaft, full height of the stack.

    North, south and a west return on each side of the doorway; the east face
    is the building's own outer wall. The doorway is left open rather than
    given doors -- the dog is kinematic and would walk through them anyway,
    and an open face is what lets the chase camera watch the car rise.
    """
    zb = floor_z(min(floors)) - SLAB_THICK
    zt = floor_z(max(floors)) + CAR_H
    rgba = "0.38 0.40 0.45 1"
    return [_box(name, *rect, zb, zt, rgba) for name, rect in SHAFT_WALLS.items()]


def car_geoms():
    """The car itself, in body-local coordinates (the body is the mocap).

    A floor plate and a lintel over the doorway: enough for the video to read
    as a car rising inside a shaft. It carries no collision role -- the dog is
    placed, not simulated -- so it is geometry only.
    """
    x0, x1, y0, y1 = CAR
    w, d = (x1 - x0) / 2, (y1 - y0) / 2
    return [
        f'<geom name="lift_plate" type="box" pos="0 0 {-PLATE_T / 2:.3f}" '
        f'size="{w:.3f} {d:.3f} {PLATE_T / 2:.3f}" rgba="0.55 0.56 0.60 1"/>',
        f'<geom name="lift_roof" type="box" pos="0 0 {CAR_H:.3f}" '
        f'size="{w:.3f} {d:.3f} 0.04" rgba="0.48 0.49 0.53 1"/>',
    ]


def car_pos(z):
    """World position of the car body when its floor is at height z."""
    x0, x1, y0, y1 = CAR
    return ((x0 + x1) / 2, (y0 + y1) / 2, z)


def _box(name, x0, x1, y0, y1, z0, z1, rgba):
    return (f'<geom name="{name}" type="box" '
            f'pos="{(x0 + x1) / 2:.3f} {(y0 + y1) / 2:.3f} {(z0 + z1) / 2:.3f}" '
            f'size="{(x1 - x0) / 2:.3f} {(y1 - y0) / 2:.3f} {(z1 - z0) / 2:.3f}" '
            f'rgba="{rgba}"/>')
