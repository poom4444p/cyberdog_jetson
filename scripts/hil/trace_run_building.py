"""run_building with traces, for the HIL rig: every 4th velocity command, place()
target and lift tick, with the board's mode, trip and LiDAR front clearance.

  python trace_run_building.py DEST [run_building's arguments]   (onboard.sh brain, TRACE=1)

A line reads: CMD t=<sim s> pose (x,y,yaw) z <body height> | vx,vy,w | board <mode>
trip <reason> F <front> L <left> R <right>, the board guard's free distances in m.
These lines are what showed, on the J4012, the dog commanded to walk while its
pose did not move.

And a BOARD line on every tick the guard changes the plan's command
(Run.respect_board): the phase (side, turn, gave up), what the plan asked, what
went to the board, and the guard's free distances.

And a [tracks] line every TRACK_LOG_S (Run.log_tracks): the tracks near the
dog, how long each has been still, and what the person guard makes of it.
"""
import math
import sys

from cyberdog.sim.robot import go2_board_robot as g

EVERY = 4
n = [0]


def show(self, tag, extra=""):
    n[0] += 1
    if n[0] % EVERY == 0:
        s = self.board._state or {}
        lidar = s.get("lidar") or {}
        x, y, th = self.get_pose()
        print(f"  {tag} t={self.now():6.1f} pose ({x:.2f},{y:.2f},{th:+.2f}) z {s.get('z') or 0:.2f} | {extra} | "
              f"board {s.get('mode')} trip {s.get('tripped')} {free(lidar)}", flush=True)


def free(lidar):
    """The board guard's free distances, m: front, left, right (- where it sees nothing)."""
    f = lambda k: "-" if lidar.get(k) is None else f"{lidar[k]:.2f}"   # noqa: E731
    return f"F {f('front')} L {f('left')} R {f('right')}"


orig_v, orig_p = g.BoardTwinRobot.set_velocity, g.BoardTwinRobot.place
orig_ride = g.BoardTwinRobot.ride_lift


def set_velocity(self, vx, vy=0.0, w=0.0):
    orig_v(self, vx, vy, w)
    show(self, "CMD", f"{vx:+.2f},{vy:+.2f},{w:+.2f}")


def place(self, xy, yaw, z=None):
    orig_p(self, xy, yaw, z)
    c = self.board._cmd
    show(self, "PLACE", f"to ({xy[0]:.2f},{xy[1]:.2f},{yaw:+.2f}) sent {c[0]:+.2f},{c[1]:+.2f},{c[2]:+.2f}")


def ride_lift(self, to_floor, floor_z, on_tick=lambda z: None):
    def tick(z):
        show(self, "RIDE", f"car floor at {z:.2f}")
        on_tick(z)
    print(f"  RIDE start to floor {to_floor}", flush=True)
    r = orig_ride(self, to_floor, floor_z, tick)
    print(f"  RIDE done, z {self.z}", flush=True)
    return r


g.BoardTwinRobot.set_velocity, g.BoardTwinRobot.place = set_velocity, place
g.BoardTwinRobot.ride_lift = ride_lift

# Every tick the board's guard changes what the plan asked (Run.respect_board):
# what the plan wanted, what went out, and what the guard saw.
from cyberdog.sim import run_building as rb  # noqa: E402

orig_respect = rb.Run.respect_board


def respect_board(self, cmd, pose):
    out = orig_respect(self, cmd, pose)
    if tuple(out) != tuple(cmd):
        s = self.robot.board._state or {}
        x, y, th = pose
        phase = ("side" if self.board_side else "turn" if self.board_turning else
                 "gave up" if self.board_gave_up else "-")
        print(f"  BOARD t={self.robot.now():6.1f} pose ({x:.2f},{y:.2f},{th:+.2f}) {phase:7s} | "
              f"plan {cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f} -> {out[0]:+.2f},{out[1]:+.2f},{out[2]:+.2f} | "
              f"{free(s.get('lidar') or {})}", flush=True)
    return out


rb.Run.respect_board = respect_board

# Every detour decision that differs from the last one, and every 4th otherwise:
# the side it was told to prefer, what each side offers at the pinch (offset,
# room), and the aim it came back with. Why a dog announced "left" and went right.
from cyberdog.sim.sensing import perception as pc  # noqa: E402

orig_free = rb.free_destination
last = [None]


def free_destination(destination, xy, live, probe=None, **kw):
    pc.TRACE = {}
    aim, off = orig_free(destination, xy, live, probe=probe, **kw)
    r, pc.TRACE = pc.TRACE, None
    key = (None if aim is None else round(math.copysign(1.0, off)) if off else 0,
           round(off, 1))
    n[0] += 1
    if key != last[0] or n[0] % EVERY == 0:
        last[0] = key
        side = lambda s: "-" if not s or s[0] is None else f"{s[1] * s[0]:+.1f}@{s[2]:.2f}"  # noqa: E731
        pin = r.get("pinch")
        print(f"  DETOUR at ({xy[0]:.2f},{xy[1]:.2f}) prefer {kw.get('prefer', 0.0):+.0f} "
              f"dest ({destination[0]:.2f},{destination[1]:.2f})"
              f"{'' if probe is None else f' probe ({probe[0]:.2f},{probe[1]:.2f})'} | "
              f"{'pinch (%.2f,%.2f) room %.2f ' % (*pin, r['worst']) if pin else ''}"
              f"straight {r.get('straight', '-')} L {side(r.get('left'))} R {side(r.get('right'))} | "
              f"aim {'None' if aim is None else '(%.2f,%.2f)' % aim} off {off:+.2f}", flush=True)
    return aim, off


rb.free_destination = free_destination

# Every VAMOS answer as judged on arrival: the safety factor the dog's speed is
# scaled by, and where the chosen path runs. A dog walking at half pace along a
# wall for 45 s (HIL 11-11 10:36) had only these to blame, and they were not logged.
orig_take = rb.Run.take_answer


def take_answer(self, floor, n, pose, destination):
    out = orig_take(self, floor, n, pose, destination)
    if out is not None:
        chosen, paths, safety = out
        x, y, yaw = pose
        end = "-" if not chosen else "(%.2f,%.2f)" % tuple(chosen[-1])
        # Heading and destination too. HIL 11-18: nothing passed in ~16% of the
        # answers asked within 5 deg of the destination, ~40% beyond 15 deg,
        # and the subgoal was in line of sight in 402 of 404 -- so `off` is
        # what to read, not corners. (Holding the ask back until the dog faces
        # the way was tried and dropped: mech lab failed 2/2 at the wing corner.)
        bear = math.degrees(abs(rb.wrap(math.atan2(destination[1] - y, destination[0] - x) - yaw)))
        print(f"  VAMOS t={self.robot.now():6.1f} pose ({x:.2f},{y:.2f}) safety {safety:.2f} "
              f"candidates {len(paths)} chosen end {end} yaw {yaw:+.2f} "
              f"dest ({destination[0]:.2f},{destination[1]:.2f}) off {bear:.0f}deg", flush=True)
    return out


rb.Run.take_answer = take_answer
rb.LOG_TRACKS = True    # [tracks] lines every TRACK_LOG_S: Track.still of each track near the dog
# main() of the module imported above, not runpy's fresh copy of it: in that
# copy Run is another class, and the patch above would not reach it.
sys.argv = ["run_building"] + sys.argv[1:]
rb.main()
