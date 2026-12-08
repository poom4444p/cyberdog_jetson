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
    assert Y1 - (uy + r) >= 0.30 and (uy - r) - Y0 >= 0.30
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
    for x, y, yaw in lift.turn_path(48):
        d = math.dist((x, y), lift.USER_XY)
        assert d <= rb.HANDLER_BEHIND + 1e-9       # the handle is never pulled taut
        # The trunk (a box) keeps clear of the user's shoulders.
        c, s = math.cos(yaw), math.sin(yaw)
        fx = (lift.USER_XY[0] - x) * c + (lift.USER_XY[1] - y) * s
        fy = -(lift.USER_XY[0] - x) * s + (lift.USER_XY[1] - y) * c
        gap = math.hypot(max(abs(fx) - lift.DOG_HALF_L, 0), max(abs(fy) - 0.155, 0))
        assert gap >= lift.USER_R + 0.10


def test_round_the_user_the_dog_stays_inside_the_car():
    for x, y, yaw in lift.turn_path(48):
        for cx, cy in dog_corners(x, y, yaw):
            assert X0 + 0.05 <= cx <= X1 - 0.20 and Y0 + 0.20 <= cy <= Y1 - 0.20
