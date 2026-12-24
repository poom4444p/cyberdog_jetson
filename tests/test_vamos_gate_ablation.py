"""Tests for the ablation switch on VAMOS's two path filters (--vamos-gate)."""
import subprocess
import sys

import pytest

from cyberdog.sim.vamos_client import VamosPolicy

POSE, DEST = (0.0, 0.0, 0.0), (3.0, 0.0)
CLEAR = [(0.5 * k, 0.0) for k in range(7)]
THROUGH_WALL = [(0.5 * k, 0.2 * k) for k in range(7)]


class RefuseAll:
    def factor(self, path, pose):
        return 0.1, {}


def _policy(**kw):
    return VamosPolicy(cam=None, is_free=lambda x, y: y < 0.5, dream=RefuseAll(), **kw)


def _verdicts(p):
    chosen, _, safety = p.deliver([CLEAR, THROUGH_WALL], POSE, DEST)
    return {round(q[-1][1], 1): v for q, _, v in p.verdicts}, chosen, safety


def test_full_is_the_default_and_keeps_both_filters():
    for p in (_policy(), _policy(gate="full")):
        verdict, chosen, _ = _verdicts(p)
        assert verdict == {0.0: "gate", 1.2: "off-map"} and chosen is None


def test_line_drops_only_the_safety_gate():
    verdict, chosen, safety = _verdicts(_policy(gate="line"))
    assert verdict == {0.0: "pass", 1.2: "off-map"}
    assert chosen[-1] == CLEAR[-1] and safety == 1.0


def test_off_drops_both():
    verdict, _, _ = _verdicts(_policy(gate="off"))
    assert verdict == {0.0: "pass", 1.2: "pass"}


def test_unknown_gate_is_an_error():
    with pytest.raises(ValueError):
        _policy(gate="none")


@pytest.mark.parametrize("flag", [["--vamos-gate", "off"], ["--no-vamos-lane"]])
def test_refused_on_a_real_dog(flag):
    r = subprocess.run([sys.executable, "-m", "cyberdog.sim.run_building", "restroom",
                        "--robot", "go2_board", *flag], capture_output=True, text=True)
    assert r.returncode == 2 and "twin only" in r.stderr
