"""moved_on: turning on the spot to face the way on counts as progress (PROGRESS_TURN)."""
import math

from cyberdog.sim import run_building as rb


def test_turning_counts_as_progress():
    mark = (10.0, 5.0, 0, 1.7)
    assert not rb.moved_on(mark, 10.0, 5.0, 1.7)
    assert not rb.moved_on(mark, 10.05, 5.0, 1.7 + 0.2)       # a wobble and a creep
    assert rb.moved_on(mark, 10.0, 5.0, 1.7 + rb.PROGRESS_TURN + 0.01)
    assert rb.moved_on(mark, 10.0, 5.0, 1.7 - 1.4)            # facing its way on, 80 deg round
    assert rb.moved_on(mark, 10.0, 5.0 + rb.PROGRESS_M + 0.01, 1.7)
    assert not rb.moved_on(mark, 10.0, 5.0, 1.7 + 2 * math.pi - 0.1)   # wraps: -0.1 rad is not a turn
