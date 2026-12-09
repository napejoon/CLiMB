"""Short ramps and thresholds: what the graded cost prices (geometry.grade_slope).

A 65 mm ramp at 12 deg runs 0.31 m, shorter than the robot. Until 3 Dec 2026 G
dropped every slope shorter than the robot, so it priced that ramp 0, like the
floor. Now only bumps and dips narrower than the robot are dropped: a change of
level is priced however short it is, and a door threshold still costs only 0 or
100 (the user's decision of 31 Oct 2026).

    python3 -m pytest sim/tools/test_short_ramp.py -q
"""
import math
import os
import sys

import numpy as np

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "src", "ramp_sim", "ramp_sim")
sys.path.insert(0, PKG)
import geometry as geo  # noqa: E402

RISE = 0.065    # the ramps at F4 rise with the building floor, 65 mm


def floor_of(profile):
    """A 4 x 3 m floor whose height is profile(x), the same across y."""
    xs = np.arange(-2.0, 2.0, geo.RES)
    X, _ = np.meshgrid(xs, np.arange(-1.5, 1.5, geo.RES))
    return profile(X)


def ramp(rise, deg):
    run = rise / math.tan(math.radians(deg))
    return lambda X: np.clip(X / run, 0.0, 1.0) * rise


def g_occ(Z):
    return geo.occupancy("graded", *geo.terrain_layers(Z), geo.Params())


def graded_cells(occ):
    return int(((occ > 0) & (occ < 100)).sum())


def test_short_steep_ramp_is_priced_like_a_long_one():
    long12 = g_occ(floor_of(lambda X: np.tan(np.radians(12.0)) * (X + 2.0)))
    middle = long12[long12.shape[0] // 2, long12.shape[1] // 2]
    short12 = g_occ(floor_of(ramp(RISE, 12.0)))
    assert 0 < middle < 100
    assert middle - 2 <= short12.max() <= middle      # was 0 before 3 Dec 2026


def test_short_gentle_ramp_is_free():
    # 4.76 deg as the simulation builds lane A: Params.slope_free (0.0831 rad)
    # sits 0.002 deg below atan(1/12), which would read occupancy 1
    assert g_occ(floor_of(ramp(RISE, 4.76))).max() == 0


def test_threshold_only_vetoes():
    for d in (0.05, 0.10, 0.20):
        for h in (0.01, 0.02, 0.03, 0.05, 0.07, 0.09):
            Z = floor_of(lambda X: np.where(np.abs(X) <= d / 2, h, 0.0))
            assert graded_cells(g_occ(Z)) == 0, (h, d)


def test_narrow_dip_only_vetoes():
    Z = floor_of(lambda X: np.where(np.abs(X) <= 0.15, -0.05, 0.0))
    assert graded_cells(g_occ(Z)) == 0


def test_a_change_of_level_is_priced_however_short():
    # a 6 cm step up: below step_max, so whether the robot can climb it at all
    # is step_max's question, not the slope cost's
    occ = g_occ(floor_of(lambda X: np.where(X >= 0, 0.06, 0.0)))
    assert graded_cells(occ) > 0 and occ.max() < 100


def test_price_never_reads_more_than_the_raw_slope():
    for sid in geo.SCENES:
        slope, _, _, grade = geo.terrain_layers(geo.build_elevation(sid)[2])
        assert (grade <= slope).all(), sid
