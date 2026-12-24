"""scripts/vamos/navitrace_eval.py: pixels to VAMOS's goal and back, and the score."""
import importlib.util
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("navitrace_eval", ROOT / "scripts/vamos/navitrace_eval.py")
nav = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nav)

W, H = 400, 300
TRUTH = [[200, 285], [150, 220], [140, 160], [220, 120], [260, 100], [270, 90]]


def test_goal_bins_come_back_to_the_same_pixel():
    for goal in ([0, 0], [123.4, 210.9], [399.9, 299.9]):
        x, y = nav.goal_loc(goal, W, H)
        assert abs(x * W / 1024 - goal[0]) <= W / 1024
        assert abs(y * H / 1024 - goal[1]) <= H / 1024
    assert nav.goal_loc([W, H], W, H) == (1023, 1023)


def test_lines_run_from_the_benchmarks_start():
    b = nav.baselines(TRUTH[-1], W, H)
    assert b["line"][0] == [200, 285] and b["line"][-1] == [270, 90]
    assert {p[0] for p in b["straight"]} == {W / 2}
    assert all(len(p) == nav.N_POINTS for p in b.values())


def test_padding_is_dropped_but_a_path_is_never_shorter_than_two():
    assert nav.trim([[1, 1], [2, 2], [3, 3], [3, 3], [3, 3]]) == [[1, 1], [2, 2], [3, 3]]
    assert len(nav.trim([[1, 1]] * 5)) == 2


def test_bend():
    assert nav.bend([[0, 0], [5, 5], [10, 10]], 100) == pytest.approx(0)
    assert nav.bend([[0, 0], [10, 20], [0, 40]], 100) == pytest.approx(0.1)


def test_score_is_the_official_one_and_the_human_path_gets_100():
    pytest.importorskip("skimage")
    pytest.importorskip("pandas")
    from navitrace_evaluation import score as nt
    seg = np.full((H, W), 15)       # sidewalk, free
    seg[:, :120] = 17               # building, 1000
    seg[:80] = 27                   # sky, 1000
    other = [[200, 285], [300, 200], [270, 90]]
    paths = [TRUTH, *nav.baselines(TRUTH[-1], W, H).values(), [[200, 285], [20, 200], [270, 90]]]
    got = nav.score_paths(paths, [TRUTH, other], seg)
    assert got == pytest.approx([nt.score(p, [TRUTH, other], seg, nav.EMBODIMENT) for p in paths])
    assert got[0] == pytest.approx(100)
    assert got[-1] < got[2]         # through the building is worse than the line
