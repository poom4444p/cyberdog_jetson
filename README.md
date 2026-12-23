# Cyberdog: a robotic guide dog on one embedded computer

This is the software of a robotic guide dog for blind users. You tell it a place, for example "room 201". The dog plans
a route through a three-floor building, takes the lift, walks around people and obstacles, and tells the user what it does.

Everything that the dog needs runs on one Jetson Orin NX (J4012). The project has only been tested in simulation and
with the Jetson in the loop (hardware-in-the-loop, HIL). **The real robot has not been tested yet.**

![A frame from a HIL run: the Jetson drives the simulated Go2 through the building](docs/hil_cafeteria.jpg)

## How it works

The design follows one rule:

- **The map** decides where to go.
- **VAMOS**, a vision-language-action model, suggests the path along the route.
- **Fixed rules** steer around obstacles and decide when to stop.

VAMOS needs about 1.8 s for one answer, so it is too slow for an object that suddenly appears. This is why the LiDAR and
fixed rules handle the obstacles. A path from VAMOS also has to pass two checks before the dog follows it: it must stay
in free space, and a simulation of the dog and the user on this path must be safe.

| Part | What it does | More |
|---|---|---|
| Language | finds the place in a spoken or typed command | [README](src/cyberdog/language/README.md) |
| Mapping | floor maps, no-go zones and the route search (A\*) | [README](src/cyberdog/mapping/README.md) |
| Planning | routes over several floors, and paths around people (CE-RRT\*) | [README](src/cyberdog/planning/README.md) |
| Simulation and driving | the simulated dog, LiDAR, people, VAMOS and the safety rules | [README](src/cyberdog/sim/README.md) |
| Board | the 500 Hz motor loop, its safety checks and the walking policy | [README](go2_board/README.md) |
| HIL rig | runs the real software on the Jetson | [README](scripts/hil/README.md) |

Two more repositories belong to the project: [go2_world](https://github.com/poom4444p/go2_world) is the simulated world
for the HIL tests, and `go2_train` trains the walking policy.

## Results

These are the results of the final version (commit `d2a997e`, December 2026).

| Test | Result |
|---|---|
| HIL, 12 rooms that were not used in development, 3 runs each | 33 of 36 runs passed |
| Simulation, 15 routes and 10 groups of people | 149 of 150 runs arrived, no collision |
| The same, with people who do not make room | 150 of 150 arrived, but too close to a person in 10 runs |
| Time for one VAMOS answer on the Jetson | 1.8 s (4.6 s at the start) |

A HIL run only passes if the dog arrives, touches nothing, and keeps its distance from people. The user on the handle may
not touch anything either.

## Limits

- All results come from simulation or HIL, and from one building.
- VAMOS does not make the dog better in this building. With the map alone, the dog arrived in 150 of 150 runs.
- When people do not make room, the dog can come too close to them.
- The simulator gives the dog its true position at the start and after each lift ride.
- The dog can only walk on flat ground.

More details are in [docs/known_limits.md](docs/known_limits.md).

## Quick start

You need a Mac with Apple Silicon and conda. This runs the dog in simulation with the map only, without VAMOS and without a Jetson.

```bash
conda create -n cyberdog_sim python=3.11 -y
conda activate cyberdog_sim
pip install -e ".[dev]"
git clone https://github.com/google-deepmind/mujoco_menagerie ~/mujoco_menagerie   # the robot model

python -m cyberdog.sim.scene.build_scene --building          # build the building once
python -m cyberdog.sim.run_building "room 201" --no-vamos --auto-confirm
```

The video is saved as `output/scene_cache/building.mp4`. At the end, the run prints if the dog arrived and if it touched
anything. To check the installation, run `pytest`.

For VAMOS, voice commands, all options and help with errors, see [docs/setup.md](docs/setup.md). For the Jetson, see
[scripts/hil/README.md](scripts/hil/README.md).

The trained models, the datasets and the recorded runs are too large for this repository, so they are not included.

## Documentation

| File | What is in it |
|---|---|
| [docs/setup.md](docs/setup.md) | installation, commands, errors and the folder layout |
| [docs/architecture.md](docs/architecture.md) | how the parts work together, and the timing |
| [docs/dreaming_safety_kpis.md](docs/dreaming_safety_kpis.md) | the safety tests and their limits (Gate D) |
| [docs/known_limits.md](docs/known_limits.md) | known problems and how they were found |
| [docs/spec.md](docs/spec.md) | the first design plan, with later changes |
| [tests/README.md](tests/README.md) | what the tests check |

## Built on

[VAMOS](https://arxiv.org/abs/2510.20818) (the path model, its code is in `vendor/VAMOS`),
[RDog](https://dl.acm.org/doi/10.1145/3613904.3642227) (the idea of the map zones and the handle),
[MuJoCo](https://mujoco.org) and the Unitree Go2 model.
