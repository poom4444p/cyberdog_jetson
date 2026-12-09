"""lift.BOARD_XY / turn_path: boarding the car with the person on the handle.

A pivot in the car swings them round a 1.35 m circle in a 1.8 m car (HIL
baseline 12-08: every floor-2/3 route touched the car's south wall), and
stopping on the centre line left them in the open face while the car moved.
So the dog stops deep and left of centre, its user wholly inside, and walks
round in front of them while they turn on the spot."""
import math

from cyberdog.sim import run_building as rb
from cyberdog.sim.scene import lift

X0, X1, Y0, Y1 = lift.CAR


def dog_corners(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = lift.DOG_HALF_L, 0.155
    return [(x + c * a - s * b, y + s * a + c * b) for a in (-hl, hl) for b in (-hw, hw)]


def test_the_user_stands_wholly_inside_the_car_and_off_its_walls():
    ux, uy = lift.USER_XY
    r = lift.USER_R
    assert ux - r >= X0 + 0.15                     # inside the open face, with margin
    assert Y1 - (uy + r) >= lift.USER_WALL - 1e-9 and (uy - r) - Y0 >= 0.30
    assert abs(math.dist(lift.USER_XY, lift.BOARD_XY) - rb.HANDLER_BEHIND) < 1e-9   # on the handle


def test_the_dog_stops_short_of_the_back_wall():
    assert X1 - (lift.BOARD_XY[0] + lift.DOG_HALF_L) >= 0.30   # the board's guard closes at 0.30


def test_the_turn_ends_facing_the_doors_at_the_users_left():
    path = lift.turn_path()
    x0, y0, yaw0 = path[0]
    x1, y1, yaw1 = path[-1]
    assert (x0, y0) == lift.BOARD_XY and abs(rb.wrap(yaw0 + math.pi / 2)) < 1e-9   # set off south
    assert (x1, y1) == lift.TURNED_XY and abs(rb.wrap(yaw1 - math.pi)) < 1e-9      # face the doors
    # Facing west, "left" is south: the dog is on its user's left.
    assert y1 < lift.USER_XY[1]


def test_round_the_user_the_dog_never_touches_them_nor_drags_them():
    for x, y, yaw in lift.turn_path(n=48):
        d = math.dist((x, y), lift.USER_XY)
        assert d <= rb.HANDLER_BEHIND + 1e-9       # the handle is never pulled taut
        # The trunk (a box) keeps clear of the user's shoulders.
        c, s = math.cos(yaw), math.sin(yaw)
        fx = (lift.USER_XY[0] - x) * c + (lift.USER_XY[1] - y) * s
        fy = -(lift.USER_XY[0] - x) * s + (lift.USER_XY[1] - y) * c
        gap = math.hypot(max(abs(fx) - lift.DOG_HALF_L, 0), max(abs(fy) - 0.155, 0))
        assert gap >= lift.USER_R + 0.10


def test_round_the_user_the_dog_stays_inside_the_car():
    for x, y, yaw in lift.turn_path(n=48):
        for cx, cy in dog_corners(x, y, yaw):
            assert X0 + 0.05 <= cx <= X1 - 0.20 and Y0 + 0.20 <= cy <= Y1 - 0.20


def gap_to_user(x, y, yaw, user):
    c, s = math.cos(yaw), math.sin(yaw)
    fx = (user[0] - x) * c + (user[1] - y) * s
    fy = -(user[0] - x) * s + (user[1] - y) * c
    return math.hypot(max(abs(fx) - lift.DOG_HALF_L, 0), max(abs(fy) - lift.DOG_HALF_W, 0))


def test_the_turn_is_planned_round_where_the_user_really_is():
    # HIL smoke 12-08: the board stopped 0.12 m short and its user, following
    # the slanted line it walked in on, stood 0.2 m south of the plan. A turn
    # planned round the plan ended 0.24 m from their shoulder and touched.
    stop = (lift.BOARD_XY[0] - 0.12, lift.BOARD_XY[1] - 0.05)
    user = (lift.USER_XY[0] - 0.10, lift.USER_XY[1] - 0.20)
    path = lift.turn_path(stop, user, 48)
    assert path[0][:2] == stop and abs(rb.wrap(path[-1][2] - math.pi)) < 1e-9
    for x, y, yaw in path:
        assert gap_to_user(x, y, yaw, user) >= lift.USER_R + 0.10
        for cx, cy in dog_corners(x, y, yaw):
            assert Y0 + 0.20 <= cy <= Y1 - 0.20 and X0 <= cx <= X1 - 0.20


def test_the_follower_rule_is_the_worlds():
    # Outside the car: rigid. In: stands while the dog pivots; drawn when taut.
    assert lift.follow(None, (44.0, 9.5), 0.0) is None
    u = lift.follow(None, lift.BOARD_XY, 0.0)
    assert u == pytest_approx(lift.USER_XY)
    assert lift.follow(u, lift.BOARD_XY, -math.pi / 2) == pytest_approx(lift.USER_XY)
    far = lift.follow(u, (lift.USER_XY[0] - 1.5, lift.USER_XY[1]), math.pi)
    assert abs(math.dist(far, (lift.USER_XY[0] - 1.5, lift.USER_XY[1])) - lift.HANDLE_L) < 1e-9


def test_the_dog_walks_out_until_its_user_is_clear_of_the_car():
    user = lift.USER_XY
    end = lift.turned_xy(user)
    out = lift.walk_out(end, math.pi, user)
    assert out[1] == end[1] and out[0] < X0                     # straight out, west
    # Walk it again to see where the user is when the dog stops there.
    u, x = user, end[0]
    while x > out[0] + 1e-9:
        x -= 0.05
        u = lift.follow(u, (x, end[1]), math.pi)
    assert lift.user_out(u)
    assert X0 - out[0] <= lift.OUT_MAX


def pytest_approx(v):
    import pytest
    return pytest.approx(v)


def test_the_turn_ends_in_the_middle_of_the_room_beside_the_user():
    # Equal margin to the right-hand wall and to the user's shoulder, so a
    # board ~0.15 m off either way touches neither (HIL smoke 12-08: planned
    # against the wall guard, it ended 0.15 m short, on its user).
    x, y = lift.TURNED_XY
    to_wall = y - lift.DOG_HALF_W - Y0
    to_user = lift.user_gap((x, y), math.pi, lift.USER_XY)
    assert abs(to_wall - to_user) < 0.02 and to_user >= 0.30


def test_a_dog_too_near_its_user_steps_away_from_them():
    # Round 2, server room (brain frame): dog (46.12, 9.26) facing the doors,
    # user (45.92, 9.66): its flank on their body.
    dog, user = (46.12, 9.26), (45.92, 9.66)
    assert lift.user_gap(dog, math.pi, user) < lift.GAP_MIN
    to = lift.side_step(dog, math.pi, user)
    assert to[0] == dog[0] and to[1] < dog[1]                    # across, away from them
    assert lift.user_gap(to, math.pi, user) >= lift.GAP_AIM - 1e-9
    assert to[1] - lift.DOG_HALF_W - Y0 >= lift.STEP_WALL       # and off the wall


def test_a_side_step_stops_at_the_wall():
    dog, user = (46.12, 9.0), (45.92, 9.35)
    to = lift.side_step(dog, math.pi, user)
    assert to[1] - lift.DOG_HALF_W - Y0 >= lift.STEP_WALL - 1e-9
    assert to[1] - lift.DOG_HALF_W - Y0 < lift.STEP_WALL + 0.011


def test_a_dog_with_room_does_not_step():
    assert lift.side_step(lift.TURNED_XY, math.pi, lift.USER_XY) == lift.TURNED_XY
