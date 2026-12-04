"""Run.person_guard: with a person's edge within GUARD_X of the body, no
command that brings any part of the body closer goes out, whichever path made
it (HIL 12-02: narrow pass, creep with no way, board pivot)."""
import math
import types

from cyberdog.sim import run_building as rb

R = rb.GUARD_PERSON_R


def person(x, y, moving=False, walked=True, r=0.25, far=3.0, still=0):
    return types.SimpleNamespace(x=x, y=y, r=r, moving=moving, walked=walked, far=far,
                                 still=still, dt=0.05)


class Robot:
    GUARDED = True

    def __init__(self):
        self.t, self.free = 0.0, None

    def now(self):
        return self.t

    def board_clearance(self):
        return self.free


def stub():
    said = []
    run = types.SimpleNamespace(robot=Robot(), ped={}, say=said.append)
    run.guard_reset = rb.Run.guard_reset.__get__(run)
    run.person_guard = rb.Run.person_guard.__get__(run)
    run.guard_reset()
    return run, said


def free(front=math.inf, left=math.inf, right=math.inf):
    return {"front": front, "back": math.inf, "left": left, "right": right}


def test_body_gap_is_to_the_box_not_the_centre():
    pose = (0.0, 0.0, 0.0)
    assert math.isclose(rb.body_gap(1.0, 0.0, pose, R), 1.0 - 0.35 - R)
    assert math.isclose(rb.body_gap(0.0, 0.5, pose, R), 0.5 - 0.15 - R)
    assert rb.body_gap(0.1, 0.0, pose) < 0.0                      # inside the body
    # turned 90 deg, the same point is now beside the dog, not ahead
    assert math.isclose(rb.body_gap(1.0, 0.0, (0.0, 0.0, math.pi / 2), R), 1.0 - 0.15 - R)


def test_a_pivot_that_sweeps_the_body_into_a_person_stands():
    # Within GUARD_X, only the way round that swings the body into them is cut.
    run, _ = stub()
    front_left = [person(0.56, 0.15)]                               # gap 0.13
    assert run.person_guard((0.0, 0.0, -0.40), (0.0, 0.0, 0.0), front_left) == (0.0, 0.0, 0.0)
    assert run.person_guard((0.0, 0.0, 0.40), (0.0, 0.0, 0.0), front_left) == (0.0, 0.0, 0.40)


def test_at_touching_distance_no_pivot_at_all():
    # D 131402: turning on the spot with person 8 at the nose, the gait crept
    # the trunk 0.1 m into them. Inside GUARD_TIGHT neither way goes out.
    run, _ = stub()
    for at in ((0.48, 0.0), (0.42, 0.10), (0.45, -0.16)):
        for w in (-0.40, 0.40):
            assert run.person_guard((0.0, 0.0, w), (0.0, 0.0, 0.0), [person(*at)]) == (0.0, 0.0, 0.0)


def test_at_touching_distance_only_a_step_away():
    run, _ = stub()
    beside = [person(0.0, 0.30)]                                    # gap 0.07
    assert run.person_guard((0.0, -0.2, 0.3), (0.0, 0.0, 0.0), beside) == (0.0, -0.2, 0.0)
    assert run.person_guard((0.3, 0.0, 0.0), (0.0, 0.0, 0.0), beside) == (0.0, 0.0, 0.0)  # alongside: not away


def test_creeping_on_at_a_standing_person_beside_the_way_stands():
    # C 113827: no way found, walking on at DETOUR pace past them.
    run, _ = stub()
    assert run.person_guard((0.3, 0.0, 0.0), (0.0, 0.0, 0.0), [person(0.62, 0.28)]) == (0.0, 0.0, 0.0)


def test_a_narrow_pass_beside_a_person_does_not_walk_on():
    # A 100748: narrow_go at PASS_V 0.40 m/s beside them.
    run, _ = stub()
    out = run.person_guard((0.40, 0.0, 0.1), (0.0, 0.0, 0.0), [person(0.75, 0.31)])
    assert out[0] == 0.0 and out[1] == 0.0


def test_stepping_away_goes_out_stepping_in_does_not():
    run, _ = stub()
    beside = [person(0.0, 0.45)]
    assert run.person_guard((0.0, -0.2, 0.0), (0.0, 0.0, 0.0), beside) == (0.0, -0.2, 0.0)
    assert run.person_guard((0.0, 0.2, 0.0), (0.0, 0.0, 0.0), beside) == (0.0, 0.0, 0.0)


def test_walking_on_but_not_turning_keeps_the_walk():
    # Alongside a person, walking straight on keeps the gap; turning towards
    # them swings the side in, so only the turn is cut.
    run, _ = stub()
    assert run.person_guard((0.1, 0.0, 0.6), (0.0, 0.0, 0.0), [person(0.0, 0.45)]) == (0.1, 0.0, 0.0)


def test_far_away_or_not_a_person_passes_the_command_through():
    run, said = stub()
    cmd = (0.4, 0.0, 0.2)
    assert run.person_guard(cmd, (0.0, 0.0, 0.0), [person(3.0, 0.0)]) == cmd
    crate = person(0.6, 0.0, walked=False, far=0.0)                 # never walked
    big = person(0.6, 0.0, r=0.8)                                   # not one person
    assert run.person_guard(cmd, (0.0, 0.0, 0.0), [crate, big]) == cmd
    assert run.guard_since is None and not said


def test_standing_still_always_goes_out():
    run, _ = stub()
    assert run.person_guard((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), [person(0.4, 0.0)]) == (0.0, 0.0, 0.0)
    assert run.guard_since is None


def test_holds_says_so_asks_then_gives_up(capsys):
    run, said = stub()
    near = [person(0.7, 0.0)]
    run.person_guard((0.3, 0.0, 0.0), (0.0, 0.0, 0.0), near)
    assert run.guard_since == 0.0 and run.ped["guarded"] == 1
    assert "PERSON GUARD holds" in capsys.readouterr().out
    run.robot.t = rb.GUARD_SAY_S
    run.person_guard((0.3, 0.0, 0.0), (0.0, 0.0, 0.0), near)
    assert said == ["Stopping. Someone is right beside me.", rb.EXCUSE]
    assert not run.guard_gave_up
    run.robot.t = rb.GUARD_GIVE_UP_S
    run.person_guard((0.3, 0.0, 0.0), (0.0, 0.0, 0.0), near)
    assert run.guard_gave_up and said.count(rb.EXCUSE) == 2
    assert "PERSON GUARD gives up" in capsys.readouterr().out


def test_a_walker_gone_by_lets_go(capsys):
    run, _ = stub()
    run.person_guard((0.3, 0.0, 0.0), (0.0, 0.0, 0.0), [person(0.7, 0.0, moving=True)])
    run.robot.t = 0.5
    assert run.person_guard((0.3, 0.0, 0.0), (0.0, 0.0, 0.0), []) == (0.3, 0.0, 0.0)
    assert run.guard_since is not None                              # not yet GUARD_RELEASE_S
    run.robot.t = 0.5 + rb.GUARD_RELEASE_S
    run.person_guard((0.3, 0.0, 0.0), (0.0, 0.0, 0.0), [])
    assert run.guard_since is None and "PERSON GUARD lets go" in capsys.readouterr().out


def test_the_board_stands_in_for_a_person_the_tracker_lost():
    run, _ = stub()
    run.person_guard((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), [person(0.62, 0.05)])  # seen at the nose
    run.robot.free = free(front=0.05)
    run.robot.t = 0.5                                               # inside the minimum range now
    assert run.person_guard((0.2, 0.0, 0.0), (0.0, 0.0, 0.0), []) == (0.0, 0.0, 0.0)
    assert run.person_guard((0.0, 0.0, -0.4), (0.0, 0.0, 0.0), []) == (0.0, 0.0, 0.0)
    run.robot.t = 0.5 + rb.GUARD_MEMORY_S + 0.1                     # forgotten: the board alone
    assert run.person_guard((0.2, 0.0, 0.0), (0.0, 0.0, 0.0), []) == (0.2, 0.0, 0.0)


def test_the_board_alone_is_not_a_person():
    run, _ = stub()
    run.robot.free = free(front=0.05, left=0.0)
    assert run.person_guard((0.2, 0.0, 0.3), (0.0, 0.0, 0.0), []) == (0.2, 0.0, 0.3)


def test_the_board_on_the_side_a_person_was_seen():
    run, _ = stub()
    run.person_guard((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), [person(0.1, 0.50)])  # left
    run.robot.free = free(left=0.05)
    run.robot.t = 0.3
    assert run.person_guard((0.0, 0.2, 0.0), (0.0, 0.0, 0.0), []) == (0.0, 0.0, 0.0)
    assert run.person_guard((0.0, -0.2, 0.0), (0.0, 0.0, 0.0), []) == (0.0, -0.2, 0.0)


def test_a_track_on_the_building_map_is_not_a_person():
    # HIL E 133938: the floor-1 trolley's centroid read as walking once; the
    # guard held the dog 8 s at it with nobody within 3 m.
    run, said = stub()
    trolley = person(0.6, 0.0)                                      # walked, person-sized
    on_map = lambda x, y: 0.02 if math.hypot(x - 0.6, y) < 0.3 else 2.0
    assert run.person_guard((0.4, 0.0, 0.0), (0.0, 0.0, 0.0), [trolley], on_map) == (0.4, 0.0, 0.0)
    assert run.guard_since is None and not said
    off_map = lambda x, y: 2.0
    assert run.person_guard((0.4, 0.0, 0.0), (0.0, 0.0, 0.0), [trolley], off_map) == (0.0, 0.0, 0.0)


def test_a_centroid_sliding_along_a_face_is_not_a_person():
    # HIL F 134426: the floor-1 trolley's centroid slid 0.4 m with the dog,
    # "moving" at its pace, and the guard stood it 8 s with nobody near.
    run, said = stub()
    slider = person(0.6, 0.0, moving=True, far=0.4)
    assert run.person_guard((0.4, 0.0, 0.0), (0.0, 0.0, 0.0), [slider]) == (0.4, 0.0, 0.0)
    assert run.guard_since is None and not said


def test_track_far_is_the_most_it_was_observed_from_where_it_was_first_seen():
    from cyberdog.sim.sensing.tracking import Track
    t = Track(0.0, 0.0, 0.2, 0.05)
    for x in (0.3, 1.2, 0.5):
        t.observe(x, 0.0, 0.2)
    assert math.isclose(t.far, 1.2)


def test_walking_past_somebody_truly_0_63_m_away_goes_out():
    # HIL G room 201, 135036: tracked at 0.44 m (the centroid of their near
    # half), truly 0.63 m centre to centre; taking a whole 0.22 m off the
    # centroid held the dog at "0.06 m" until it gave the corridor up.
    run, _ = stub()
    pose = (34.58, 10.35, math.radians(175))
    assert run.person_guard((0.40, 0.0, 0.27), pose, [person(34.48, 9.92)]) == (0.40, 0.0, 0.27)


def test_a_walked_track_left_still_on_something_is_let_go():
    # HIL H 140502: a walked track sat 25 s on the floor-3 obstacle with
    # nobody within 1.25 m, and stopped the board's own turn. Not held for
    # yet (see GUARD_STICKY_R): fresh guards each time.
    ticks = int(rb.GUARD_STILL_S / 0.05) - 1                         # just inside
    run, _ = stub()
    assert run.person_guard((0.0, 0.0, -0.4), (0.0, 0.0, 0.0), [person(0.56, 0.15, still=ticks)]) == (0.0, 0.0, 0.0)
    run, _ = stub()
    assert run.person_guard((0.0, 0.0, -0.4), (0.0, 0.0, 0.0), [person(0.56, 0.15, still=ticks + 2)]) == (0.0, 0.0, -0.4)


def test_a_still_track_never_held_for_is_not_a_person():
    run, _ = stub()
    ticks = int(rb.GUARD_STILL_S / 0.05) + 2
    assert run.person_guard((0.0, 0.0, -0.4), (0.0, 0.0, 0.0), [person(0.56, 0.15, still=ticks)]) == (0.0, 0.0, -0.4)
    assert run.guard_since is None


def test_a_person_held_for_stays_one_past_guard_still_s():
    # HIL O biology r1 132735: person 8 stood beside the floor-3 cartons, the
    # guard held 14 s, the track aged out of GUARD_STILL_S and the same command
    # walked the dog past at 0.52 m.
    run, _ = stub()
    cmd, pose = (0.20, 0.0, 0.15), (42.53, 10.00, math.radians(157))
    ticks = int(rb.GUARD_STILL_S / 0.05)
    assert run.person_guard(cmd, pose, [person(41.86, 9.72, still=ticks - 1)])[:2] == (0.0, 0.0)
    for k in range(1, 20):
        run.robot.t = 0.5 * k
        out = run.person_guard(cmd, pose, [person(41.86 + 0.01 * (k % 2), 9.72, still=ticks + 10 * k)])
        assert out[:2] == (0.0, 0.0)                                 # never the walk past
    assert run.guard_since == 0.0


def test_a_held_person_past_guard_still_s_does_not_stop_a_turn_on_the_spot():
    # HIL P chemistry r3 141520: a track kept on the floor-3 cartons stopped
    # the board's turn on the spot 25 s with nobody within 0.86 m.
    run, _ = stub()
    pose = (42.44, 8.96, math.radians(-80))
    ticks = int(rb.GUARD_STILL_S / 0.05)
    assert run.person_guard((0.0, 0.0, 0.40), pose, [person(41.81, 9.12, still=ticks - 1)]) == (0.0, 0.0, 0.0)
    run.robot.t = 0.5
    assert run.person_guard((0.0, 0.0, 0.40), pose, [person(41.81, 9.12, still=ticks + 10)]) == (0.0, 0.0, 0.40)


def test_a_held_person_past_guard_still_s_at_touching_distance_no_turn():
    run, _ = stub()
    ticks = int(rb.GUARD_STILL_S / 0.05)
    p = (0.35 + R + 0.05, 0.10)                                      # 0.05 m off the nose
    run.person_guard((0.3, 0.0, 0.0), (0.0, 0.0, 0.0), [person(*p, still=ticks - 1)])
    assert run.guard_since == 0.0
    run.robot.t = 0.5
    assert run.person_guard((0.0, 0.0, 0.8), (0.0, 0.0, 0.0), [person(*p, still=ticks + 10)]) == (0.0, 0.0, 0.0)


def test_a_held_still_track_elsewhere_is_not_kept():
    run, _ = stub()
    ticks = int(rb.GUARD_STILL_S / 0.05)
    run.person_guard((0.0, 0.0, -0.4), (0.0, 0.0, 0.0), [person(0.56, 0.15, still=ticks - 1)])
    assert run.guard_since == 0.0
    run.robot.t = 0.1
    # The held track is gone; a still one 0.5 m from where it was is not it.
    assert run.person_guard((0.0, 0.0, -0.4), (0.0, 0.0, 0.0),
                            [person(0.56, -0.35, still=ticks + 5)]) == (0.0, 0.0, -0.4)


def test_track_still_counts_ticks_since_it_last_moved():
    from cyberdog.sim.sensing.tracking import Track, WINDOW
    t = Track(0.0, 0.0, 0.2, 0.05)
    for k in range(WINDOW + 2):
        t.observe(0.1 * (k + 1), 0.0, 0.2)                          # 2 m/s
    assert t.moving and t.still == 0
    x = t.x
    for _ in range(WINDOW + 5):
        t.observe(x, 0.0, 0.2)
    assert not t.moving and t.still > 0


def test_tracks_are_logged_with_how_long_they_have_been_still(monkeypatch, capsys):
    # HIL O biology r1, HIL S chemistry r1: whether a held track had aged out
    # of GUARD_STILL_S was guessed from the timing, never logged.
    run, _ = stub()
    run.log_tracks = rb.Run.log_tracks
    monkeypatch.delenv("CYBERDOG_TRACE", raising=False)
    run.person_guard((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), [person(1.0, 0.0)])
    assert "[tracks]" not in capsys.readouterr().out                # only with TRACE
    monkeypatch.setenv("CYBERDOG_TRACE", "1")
    ticks = int(rb.GUARD_STILL_S / 0.05)
    tracks = [person(0.56, 0.15, still=ticks - 10), person(1.5, 0.0, far=0.5),
              person(9.0, 0.0)]
    run.person_guard((0.3, 0.0, 0.0), (0.0, 0.0, 0.0), tracks)       # holds for the first
    out = capsys.readouterr().out
    assert "[tracks] t=   0.0s dog (0.00, 0.00, 0 deg):" in out
    assert "(0.56, 0.15) gap 0.21 r0.25 far3.0 still 19.5s walking" in out
    assert "(1.50, 0.00) gap 1.15 r0.25 far0.5 still 0.0s not a person" in out
    assert "(9.00, 0.00)" not in out                                 # past TRACK_LOG_M
    run.robot.t = 0.5                                                # inside TRACK_LOG_S
    run.person_guard((0.3, 0.0, 0.0), (0.0, 0.0, 0.0), [person(0.56, 0.15, still=ticks + 10)])
    assert "[tracks]" not in capsys.readouterr().out
    run.robot.t = 1.0
    run.person_guard((0.3, 0.0, 0.0), (0.0, 0.0, 0.0), [person(0.56, 0.15, still=ticks + 20)])
    out = capsys.readouterr().out
    assert "held (0.56, 0.15)" in out and "still 21.0s sticky" in out
    run.guard_reset()
    run.robot.t = 2.0
    run.person_guard((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), [person(0.56, 0.15, still=ticks + 40)])
    assert "still 22.0s aged" in capsys.readouterr().out
