# Tests

How to run every test in this folder, what each one checks, and what it needs.
Run everything from the **repo root** in the `cyberdog_sim` environment (not
`vamos_mac`):

```bash
conda activate cyberdog_sim
```

| What | Command | Time | Needs |
|---|---|---|---|
| Unit tests | `pytest` | ~45 s | the building scene for a few (skipped without it) |
| Self-test, every stage | `python tests/selftest.py` | ~5 min | the building scene |
| Self-test, one stage | `python tests/selftest.py lidar` | 1–40 s | the building scene |
| Location check | `python tests/test_locations.py` | ~2 s | nothing |
| Location check with the parser | `python tests/test_locations.py --with-model` | slow | the trained parser |

Before a commit, run `pytest` and `python tests/selftest.py`. Both should end
clean (`636 passed` as of 2026-11-23, `ALL PASS`).

## Before the first run

1. Install the package and the Go2 model -- step 1 of the
   [setup guide](../docs/setup.md#1-install). `MENAGERIE_PATH` must be set if the
   menagerie is not at `~/mujoco_menagerie`.
2. Build the building scene once. The self-test needs it; the unit tests do not:

   ```bash
   python -m cyberdog.sim.scene.build_scene --building
   ```

   Rebuild it after changing the map, the lift or the obstacles.

---

## 1. Unit tests (`pytest`)

Mostly no simulator and no scene; the few that load the building scene (the
twin robots) skip without it, and `test_camera_link.py`'s cross-check skips
without `go2_world` installed (`pip install -e ../go2_world`). `pytest` runs
every `test_*.py` file here and skips `selftest.py` on purpose (`pyproject.toml`).

```bash
pytest                                  # all of them
pytest tests/test_astar.py              # one file
pytest tests/test_astar.py -k corner    # tests whose name matches
pytest -q                               # quieter
```

| File | Checks | Tests |
|---|---|---|
| `test_occupancy_grid.py` | The occupancy grid: construction, world ↔ grid coordinates, editing cells, save/load | 14 |
| `test_astar.py` | The A\* planner: search, path simplification, checkpoints, config | 24 |
| `test_behavior_layer.py` | Zones: point-in-zone tests, queries where zones overlap and what action wins, save/load | 22 |
| `test_router_approach.py` | Where the dog stands when asked for a no-go place like the stairs, on every floor | 9 |
| `test_overlay_labels.py` | Room labels in the video: projected where the camera sees them, never overlapping | 16 |
| `test_dataset.py` | The command parser's training vocabulary (no model needed) | 22 |
| `test_handle.py` | The Smart Handle mock and the safety mux: a tug stops and latches until continue, a pull lowers the pace, a push only undoes a pull, and no force leaves every command unchanged | 25 |
| `test_affordance_data.py` | The affordance data contract shared with the Isaac Lab collector: the elevation patch (frame, highest-wins, NaN for unseen), the ground under the dog, the shard format; and the labels -- walkable / caution / not walkable, bumps measured on the path only, a ramp is a slope not a bump, the gait's own rocking is not a failure | 27 |
| `test_affordance_model.py` | The affordance network's plumbing (needs torch): input features and the jump map (an unseen border is not an edge), left-right mirroring, the 0.2 refusal rule, save/load | 10 |
| `test_affordance_runtime.py` | The affordance network on a running dog: the elevation memory (the ceiling is not ground, a person who walked on leaves no ghost, what was not seen again is remembered, it forgets after 3 m, a new floor starts empty, a wall the map knows reads as floor but a crate beside it does not) and the walk-ahead target in the dog's frame | 13 |
| `test_router_stairs.py` | Lift or stairs for a floor change: the lift unless out of service or 2x and 30 m further; the stair waiting point is outside the stairwell; walking routes never cross one | 14 |
| `test_ce_rrt.py` | CE-RRT\* on synthetic corridors (no map, no sim): a straight line when the corridor is empty, curves not pivots, passing someone walking towards it with the chance margin, no plan when the corridor is shut, same seed same plan, the warm start keeping its side, letting someone overtake, a goal short of the next corner, fast enough for the control loop | 11 |
| `test_pedestrians.py` | The two crowds: oblivious (the stress test) and aware (makes room for the dog and its user), stepped by hand beside a dog that is just a pose | 12 |
| `test_control.py` | `sim/control.py`: when a waypoint counts as reached | 6 |
| `test_describe_person.py` | What the person on the handle is told about somebody the dog is waiting for | 6 |
| `test_autolabel.py` | `sim/autolabel.py`: a walked path turned into a VAMOS training pair, checked against the projector the live loop uses | 13 |
| `test_fuzzy_intent.py` | The intent parser's place matching: a near miss from speech-to-text is matched, never taken on trust | 103 |
| `test_dream_gate.py` | The VAMOS gate's chance constraint P(safe) >= 0.8 with confidence: when the dream stops, dreams more, passes or refuses | 9 |
| `test_dream_timing.py` | Dreaming time per frame against the 50 ms control tick: counted, worst kept, overruns counted, nothing counted without a dream | 4 |
| `test_dream_off_tick.py` | On the board the dream runs on the VAMOS worker, not the tick (twin unchanged); the worker judges from the latest published pose; the live clearance field is never seen cleared mid-update; the board counts late brain ticks | 5 |
| `test_brain_ticks.py` | The board's per-tick log: a stand or lift ride is a gap, not a late tick; ticks tagged by a CE-RRT* search, a VAMOS ask or the worker dreaming during them; the end-of-run histogram and breakdown | 5 |
| `test_vamos_affordance.py` | The affordance stage on VAMOS's candidates: what a refusal, a pass and "cannot say" do | 14 |
| `test_vamos_steer.py` | The language preference in the VAMOS prompt (`--vamos-steer`) | 9 |
| `test_vlm_worker.py` | The VAMOS call on a worker thread: the control loop keeps ticking while it runs; an answer from an ended leg is not judged | 6 |
| `test_frame_log.py` | `--frame-log`: the frame VAMOS got and what became of its answer, on disk | 3 |
| `test_loc_head_goal_tail.py` | The VAMOS server's `--goal_tail` with a scripted model (needs torch) | 10 |
| `test_go2_board_robot.py` | `Go2BoardRobot` and the twin against go2_board's end of the link over localhost UDP | 18 |
| `test_board_model_robot.py` | `--robot twin-board`: the twin turning late and short, stopped by the board's guard | 7 |
| `test_camera_link.py` | The dog's camera from go2_world (`CameraLink`) and `BoardTwinRobot.get_image` | 6 |
| `test_map_fix.py` | The board's pose put back on the map (`sensing/map_fix.py`) | 9 |
| `test_robot_interface.py` | The twin keeps to the interface the real dog plugs into | 4 |
| `test_respect_board.py` | The brain works with the board's LiDAR guard, never backs into the person on the handle | 23 |
| `test_step_aside_board.py` | Stepping aside on go2_board: the board's guard has the last word on the room sideways | 6 |
| `test_spare_handler.py` | A turn that would put the person on the handle into a wall waits, then goes | 10 |
| `test_block_reroute.py` | Blocked: go round, ask when there is no way round, then find another way | 5 |
| `test_follow_overtake.py` | Somebody slower ahead: followed at a gap, or overtaken on the left when clear | 19 |
| `test_overtaking.py` | People coming up behind are let past, not waited for | 6 |
| `test_lanes_and_passing.py` | Keeping to the right-hand lane and passing people in the other lane | 5 |
| `test_narrow_gap.py` | A gap beside the floor-1 trolley: wait for somebody in it, then through the other lined up | 14 |
| `test_hold_side.py` | A committed detour side survives one tick of scan noise | 4 |
| `test_plan_backoff.py` | CE-RRT\* is not searched every tick after a search found nothing | 4 |
| `test_plan_hold.py` | A plan being walked is checked and kept, not searched again every replan | 4 |
| `test_pose_test.py` | `LiveClearance.pose_test` gives CE-RRT\* the same answer as go_round's rules, faster | 10 |
| `test_memory_grid.py` | `LiveClearance.remember`'s grid builds the same field as the old dict | 2 |
| `test_tracking.py` | The tracker: coasting does not make a track move on its own | 4 |
| `test_center_doors.py` | Walk lines go through doorways square and in the middle | 19 |
| `test_widen_corners.py` | A right turn out of the right-hand lane swings wide of the corner | 10 |
| `test_funnel.py` | Steering into a doorway on its axis | 10 |
| `test_glide.py` | The scripted metres in and out of the lift car end where they were meant to | 4 |
| `test_lift_exit.py` | Out of the lift: where to stand and which way to turn | 8 |
| `test_floor_guard.py` | The simulated floor guard (history, outside SCOPE) | 13 |

## 2. Location check (`test_locations.py`)

A script, not a pytest file. It checks that the building matches what the
command parser can say:

```bash
python tests/test_locations.py                 # map only
python tests/test_locations.py --with-model    # also runs the trained parser
```

- Every place the parser can output exists in `data/building/locations.json`.
- Every place is on free floor.
- There is a route from the main entrance to each one, and the stairs are
  refused as unsafe.

A good run ends with `Map check: 45/45 locations OK` and `All good.`
`--with-model` needs the trained parser (docs/setup.md, step 2) and the
`[language]` extras.

## 3. Self-test (`selftest.py`)

The whole twin, one layer at a time, so a failure names the layer that broke.
Every check prints `[PASS]` or `[FAIL]` with the number it judged on, and the
run ends with `ALL PASS` or a list of what failed.

```bash
python tests/selftest.py                  # every stage, bottom-up
python tests/selftest.py run              # just one
python tests/selftest.py lidar crowd      # several
```

Stages run bottom-up. **Fix the first failure first**: a broken scene fails
every stage above it.

| Stage | Checks | Time |
|---|---|---|
| `scene` | The building and the dog are the right size, and the walls are where the map says | ~1 s |
| `lidar` | The sensor sees a crate that is not on the map, fast enough for a 20 Hz loop | ~1 s |
| `perception` | Crates are flagged as obstacles, and an empty corridor is not | ~2 s |
| `destination` | A goal inside a crate is moved beside it, and a clear goal is left alone | ~2 s |
| `latency` | What the sensing layers cost per control tick | ~2 s |
| `crowd` | A person is told apart from a crate, and the dog stops for someone coming towards it | ~2 s |
| `dreaming` | The path safety score (Gate B of `docs/dreaming_safety_kpis.md`): safe vs unsafe, calibrated against real drives, stable across seeds | ~40 s |
| `vamos` | The VAMOS client against a **fake** server, and shadow mode (Gate C): steering and shadow runs give identical commands | ~20 s |
| `affordance` | The affordance network (needs `models/affordance/mlp.pt`) walked up to every crate on the map with real scans: no walk into a box is passed, and a wall the map knows does not make it refuse. Reports, without failing, walks whose body only touches at the end and clear walks beside a box that it refuses | ~6 s |
| `handle` | The person on the handle overrules the dog: a tug stops it where it stands until continue (walking and boarding the lift), with no continue the run ends there, the lift waits at its doors for a continue of its own, and an idle handle changes no command | ~5 s |
| `run` | The whole stack on 8 routes across all 3 floors, plus `room 201` with three people twice: as `run_building` runs by default (aware crowd, CE-RRT\*) and as the stress test (`--crowd oblivious --planner map`). Each must arrive with no collision, no pedestrian contact, and **no contact for the person on the handle** | ~45 s |
| `run-board` | `run`'s routes again on `--robot twin-board`: the twin turning as go2_board walks the dog (late, short, a pivot about a fifth of what it asks; fitted from HIL logs) and stopped by the board's own LiDAR guard, at the policy's own clock (1.0). Same checks | ~45 s |

The `vamos` stage runs its own stand-in server. It needs neither the real
VLM server nor `vamos_mac`.

To run without switching environments:

```bash
conda run -n cyberdog_sim --no-capture-output python tests/selftest.py
```

---

## 4. Checks by hand

These are not in any test file yet. Use them when a change touches steering,
avoidance or people.

### One route, with its full report

```bash
python -m cyberdog.sim.run_building "room 201" --auto-confirm --no-video              # needs the VLM server
python -m cyberdog.sim.run_building "room 201" --auto-confirm --no-video --no-vamos   # map route only
```

The last lines are the verdict. Lines in capitals are problems:

| Line | Means |
|---|---|
| `ARRIVED` / `FAILED` / `STOPPED` | Did it get there (`STOPPED`: the person on the handle stopped it) |
| `FAILED BY <layer>:` / `STOPPED BY handle:` | Which layer ended the run, and why: `perception` (no way past what the LiDAR saw), `control` (ran out of ticks), `behavior layer` (entered a no-go zone), `planning`, `vamos`, `handle` |
| `REFUSED BY <layer>:` | The run never started: `language` (no destination in the command) or `planning` (no such place or floor, no accessible route) |
| `STOPPED BY language:` | A destination matched fuzzily (`"libary"`) was not confirmed on the handle |
| `COLLISIONS:` | The dog's body touched a wall or an obstacle (`collisions: none` if clean) |
| `HANDLER:` | The person on the handle touched something (`handler: none` if clean) |
| `CONTACT:` | Came within 0.55 m of a pedestrian (`contact: none` if clean) |
| `commands: … sha256 …` | Fingerprint of every command sent; two runs match only if they drove identically |

Drop `--no-video` to get an MP4 (`--out path.mp4`). The left panel films the
dog from the front, so it is mirrored: the dog's right is on the screen's left.

### Pedestrian sweep

People make runs sensitive: one small change moves the whole run onto a
different path. Judge a change on many seeds, not one. This runs the defaults
(VAMOS, aware crowd, CE-RRT\*), so the VLM server must be up; add
`--no-vamos --crowd oblivious --planner map` for the map-only stress test the
40-seed figures below were measured on:

```bash
for s in $(seq 1 20); do
  echo "seed $s: $(python -m cyberdog.sim.run_building 'room 201' --pedestrians 3 --seed $s \
      --auto-confirm --no-video 2>&1 | grep -E '^(FAILED|COLLISIONS|HANDLER|CONTACT)' | tr '\n' ' ')"
done
```

A seed that prints nothing arrived clean. Use more seeds than you think: on
20, one change looked like a regression that 40 showed was one seed. Change
`seq 1 20` to `seq 1 40` above. Measured over 40 seeds after the box-pinch
fixes: all arrive, no dog collisions, 6 seeds with handle contact (5.8 s, all
walls), 7 with pedestrian contact (8.5 s).

### With VAMOS

Start the real server first (docs/setup.md, step 6), then:

```bash
python -m cyberdog.sim.run_building "second floor restroom" --nlu --vamos \
    --pedestrians 4 --seed 2 --auto-confirm --no-video --vlm-latency 1.8
```

Always pass `--vlm-latency` when comparing runs. With it, the same command
repeats tick for tick (same `commands:` sha256). Without it, answers land after
the server's measured response time, which varies, and runs drift.
`--vamos-sample` makes VAMOS sample randomly again. Don't use it when comparing.

### Gate D (VAMOS vs map-only)

The promotion test in `docs/dreaming_safety_kpis.md`: every route × at least
3 pedestrian seeds, once without and once with `--vamos` (same command, same
crowd), scored on D1–D8. Start the VAMOS server first, then:

```bash
python scripts/gate_d.py                                   # 7 routes x seeds 1 2 3 = 42 runs, ~20 min
python scripts/gate_d.py --seeds 1 2 3 4 5                 # more seeds
python scripts/gate_d.py --routes "room 101" --seeds 1     # one pair, a quick check
python scripts/gate_d.py --resume output/gate_d/<time>     # finish a campaign that stopped
```

The VAMOS server has died part-way through long campaigns (after 6–21
candidate runs). When that happens the script says so and prints the
`--resume` command: restart the server and run it. It keeps every run that
finished cleanly (a candidate run only if VAMOS answered every call) and
drives the rest into the same directory, with the same routes and seeds.

`gate_d.py` drives the aware crowd by default, as `run_building` does, but
**not** CE-RRT\*: `--planner` stays `map`, because Gate D judges VAMOS, and
with the planner in both arms one reshuffled encounter fails D3. Pass
`--crowd oblivious` for the stress test.

It prints one line per run as it finishes, then the D1–D8 table and
`Gate D: PASS` or `FAIL` (exit code 0 or 1). Every run's full output is kept
under `output/gate_d/<time>/`, with `summary.json` beside it. The candidate
runs always use `--vlm-latency 1.8`, so a rerun gives the same numbers. A
candidate run in which VAMOS was never called, or a call failed, counts
against D8: it would otherwise pass by quietly being the baseline.

One pair by hand, to look at a single result:

```bash
python -m cyberdog.sim.run_building "room 101" --pedestrians 3 --seed 1 --auto-confirm --no-video \
    --no-vamos
python -m cyberdog.sim.run_building "room 101" --pedestrians 3 --seed 1 --auto-confirm --no-video \
    --vamos --vlm-latency 1.8
```

### The planner's gate (CE-RRT\* vs waiting)

CE-RRT\* is judged against itself switched off, per arm, on Gate D's bars
(P2-P7 in `docs/dreaming_safety_kpis.md`). Run two Gate D campaigns with the
same routes, seeds, crowd and VAMOS model, the first with `--planner map` (the
default) and the second with `--planner cerrt`, then compare them:

```bash
python scripts/planner_ab.py output/gate_d/<without> output/gate_d/<with>
```

---

## When something fails

- **`no building scene yet`** or **`no scene yet`** -- build it (see [Before the first run](#before-the-first-run)).
- **The Go2 model cannot be found** -- `MENAGERIE_PATH` is not set in this
  shell. Set it, then `conda activate cyberdog_sim` again.
- **`ModuleNotFoundError: cyberdog` or `mujoco`** -- wrong environment. Run
  `conda activate cyberdog_sim`, or `pip install -e ".[language,dev]"` if it
  was never installed.
- **`VAMOS server is not answering`** -- `run_building` steers with VAMOS by
  default, and `--shadow` asks it too. Start it (docs/setup.md, step 6), or pass
  `--no-vamos` for the map route alone.
- **A `run` route fails** -- rerun that one route by hand (section 4) to see
  its full report, then run the lower stages to find which layer moved.
