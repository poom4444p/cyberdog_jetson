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
TURN_GAP = 0.35                 # m planned between the trunk and the user's shoulder once turned.
                                # The board cuts the end of the turn ~0.1 m towards them, the
                                # brain's pose is ~0.06 m off the world's, and the trunk swings
                                # setting off: 0.24 planned left ~0.03 m and touched (HIL smoke 12-09)
TURN_BACK = 0.10                # m the dog ends nearer the doors than its user
DOG_HALF_W = 0.155              # m, the trunk's half width
TURN_TAIL = 0.25                # m walked straight on at the end of the turn (turn_path)
END_WALL = 0.20                 # m, the trunk's side to the right wall once turned: the
                                # board's guard band is 0.30 m off its centre line (0.355 here)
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
    doors, TURN_BACK further in than them, its trunk TURN_GAP from their
    shoulder -- but never nearer the right-hand wall than END_WALL."""
    return (user[0] + TURN_BACK, max(user[1] - USER_R - DOG_HALF_W - TURN_GAP,
                                     CAR[2] + DOG_HALF_W + END_WALL))


TURNED_XY = turned_xy(USER_XY)


def turn_path(start=BOARD_XY, user=USER_XY, n=24):
    """[(x, y, yaw)] from `start` (the dog, facing in: east) to turned_xy(user)
    facing the doors (west): a quarter of an oval round the front of the
    user, clockwise, the dog's heading along it, then TURN_TAIL straight on
    to the end. Planned round where the user is, not where they were meant
    to be: the dog stops a little short on a board and its user follows the
    line it walked in on. The straight tail is where a board, which cuts the
    oval ~0.15 m towards its user and cannot step sideways to make it up,
    walks onto the end line (HIL smoke 12-09: 5/5 ended 0.15-0.2 m short)."""
    import math
    end = turned_xy(user)
    tail = min(TURN_TAIL, max(start[0] - end[0] - 0.3, 0.0))
    cx, cy = end[0] + tail, start[1]
    a, b = start[0] - cx, start[1] - end[1]
    out = []
    for k in range(n + 1):
        phi = -math.pi / 2 * k / n
        out.append((cx + a * math.cos(phi), cy + b * math.sin(phi),
                    math.atan2(-b * math.cos(phi), a * math.sin(phi))))
    m = max(int(round(tail / 0.05)), 0)
    for k in range(1, m + 1):
        out.append((cx - tail * k / m, end[1], math.pi))
    return out


# The gap is measured, not stepped: in the car the board's guard and the
# policy's sideways deadzone (run_building.VY_MIN) leave no sideways step
# (HIL smoke 12-09: asked one, it walked 0.08 m forward instead). Run.lift_gap
# logs it after the turn and when the doors open; under GAP_MIN is flagged.
GAP_MIN = 0.20                  # m, the trunk to the user's shoulder, in the brain's frame
PASS_CLEAR = 0.10               # m, the dog's rear past its user's front before it edges back


def user_gap(dog_xy, dog_yaw, user):
    """m between the dog's trunk (a box along its heading) and its user's
    shoulder (a disc of USER_R); negative is overlap."""
    import math
    c, s = math.cos(dog_yaw), math.sin(dog_yaw)
    dx, dy = user[0] - dog_xy[0], user[1] - dog_xy[1]
    fx, fy = dx * c + dy * s, -dx * s + dy * c
    return math.hypot(max(abs(fx) - DOG_HALF_L, 0), max(abs(fy) - DOG_HALF_W, 0)) - USER_R


def out_y(dog_y, user):
    """The y the dog walks out to: away from its user beside it, to TURN_GAP
    if the car leaves room, never nearer the right-hand wall than END_WALL --
    and never towards them. Passing them on the way out is where the trunk
    touched, setting off (HIL smoke 12-09, floor 3)."""
    if user is None:
        return dog_y
    want = max(user[1] - USER_R - DOG_HALF_W - TURN_GAP, CAR[2] + DOG_HALF_W + END_WALL)
    return min(dog_y, want) if dog_y < user[1] else dog_y


def walk_out(dog_xy, dog_yaw, user, step=0.05):
    """Where the dog has walked to, straight out (west) from dog_xy -- by way
    of pass_xy, edged away from its user -- once the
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


def pass_xy(dog_xy, user):
    """Where the dog edges to on the way out, away from its user (out_y), until
    its trunk is past them: its rear PASS_CLEAR west of their front. From
    there it walks back to its own line (walk_out): a dog that stayed edged
    over turned out of the car with them swung into the corridor's south wall
    (HIL smoke 12-09, room 204 / room 303). None when there is no edging."""
    if user is None or out_y(dog_xy[1], user) == dog_xy[1]:
        return None
    return (min(dog_xy[0], user[0] - USER_R - DOG_HALF_L - PASS_CLEAR), out_y(dog_xy[1], user))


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
