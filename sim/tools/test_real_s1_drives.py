#!/usr/bin/env python3
"""The measures real_s1_fig.py takes from an S1 drive (PROTOCOL_TH.md 7.2), on synthetic tracks
over the surveyed ramps.

    python3 sim/tools/test_real_s1_drives.py        (or pytest sim/tools/test_real_s1_drives.py)
"""
import contextlib
import csv
import io
import json
import math
import os
import tempfile

import numpy as np

import real_s1_fig as s1

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "..", "..", "thesis", "experiments", "real_ramps", "ramps_20261207.json"),
          encoding="utf-8") as f:
    RAMPS = json.load(f)["ramps"]       # the seam between the ramps is at y 0.08 to 0.10
V, HZ, X0, X1 = 0.3, 10.0, -2.5, 8.0


def track(y, noise=0.01, rest=5.0, seed=1):
    """Pose samples of a robot that stands `rest` s, drives from X0 to X1 along y at V and stands
    again, with `noise` m (1 sigma) on every sample."""
    n = int(rest * HZ)
    x = np.r_[np.full(n, X0), np.arange(X0, X1, V / HZ), np.full(n, X1)]
    return np.c_[x, np.full(len(x), y)] + np.random.default_rng(seed).normal(0, noise, (len(x), 2))


def test_length_ignores_pose_noise():
    d = s1.drive_summary(track(0.60), RAMPS)
    assert abs(d["length_m"] - (X1 - X0)) < 0.01 * (X1 - X0), d["length_m"]


def test_sides_stay_on_one_ramp_when_0_15_m_clear_of_the_seam():
    d = s1.drive_summary(track(0.50), RAMPS)                # right side at y 0.25
    assert d["centre"] == ["12 deg"] and d["sides"] == ["12 deg"], d


def test_a_side_on_the_other_ramp_is_reported():
    d = s1.drive_summary(track(0.25, noise=0.0), RAMPS)     # right side at y 0.00, on the 1:12 ramp
    assert d["centre"] == ["12 deg"] and d["sides"] == ["12 deg", "1:12"], d


def test_the_ramp_the_plan_crosses_is_reported():
    plan = np.c_[np.linspace(X0, X1, 200), np.full(200, -0.26)]
    d = s1.drive_summary(track(-0.26), RAMPS, plan)
    assert d["plan"] == ["1:12"] and d["centre"] == ["1:12"], d


def test_travel_time_runs_from_the_first_to_the_last_velocity_command():
    t = np.arange(0, 45, 0.05)
    v = np.where((t >= 5.0) & (t < 40.0), 0.3, 0.0)
    v[(t >= 20.0) & (t < 21.0)] = 0.0                       # a pause on the way is still travel
    assert abs(s1.moving_time(t, v) - 35.0) < 0.11, s1.moving_time(t, v)


def test_no_velocity_command_gives_no_time():
    assert s1.moving_time(np.arange(0, 5, 0.05), np.zeros(100)) is None


def test_the_pitch_of_a_drive_takes_its_rest_from_the_wheel_odometry():
    # the gyro takes a straight drive on a level floor for rest (test_climb_pitch.py); /odom does not.
    # 5.3 deg of ramp, the nose 0.3 deg up while driving, wheels turning from 3 s to 13 s.
    t, gyro, acc, to, pos, _ = s1.cp.synth(5.3, approach=3.0, settle_deg=0.3)
    cmd = np.c_[to, np.where((to >= 3.0) & (to < 13.0), 0.2, 0.0)]
    pose = np.c_[track(-0.26), np.zeros(len(track(-0.26)))]            # read_drive gives x, y, yaw
    drive = pose, None, cmd, np.c_[t + 1.7e9, gyro, acc], np.c_[to + 1.7e9, pos[:, :2]]
    keep, s1.read_drive = s1.read_drive, lambda bag: drive
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rows, _ = s1.drives_table(["ramp_x_s1_G_01"], RAMPS)
    finally:
        s1.read_drive = keep
    assert abs(float(rows[0]["pitch_deg"]) - 5.6) < 0.2 and float(rows[0]["imu_drift_deg"]) < 0.3, rows[0]


def ramp_track(r, off, skew_deg, hz=1.0, v=0.2):
    """Pose samples (x, y, yaw) at hz of a robot driving straight from 1 m before the
    foot of ramp r to 1 m past its top. It crosses the foot `off` m from the centre line, towards
    the second foot point, its heading `skew_deg` left of uphill (so it drifts back to the first)."""
    a, u, n, w, run = s1.footprint(r)
    d = math.radians(skew_deg)
    h = math.cos(d) * n - math.sin(d) * u
    s = np.arange(-1.0, run + 1.0, v / hz)                  # no sample falls on the foot line itself
    return np.c_[a + (w / 2 + off) * u + np.outer(s, h), np.full(len(s), math.atan2(h[1], h[0]))]


def test_a_drive_up_the_centre_line_has_no_skew_and_the_margin_of_the_ramp_width():
    for r in RAMPS:                     # 12 deg: 1.07 m wide.  1:12: 1.01 m wide.  The body is 0.50 m
        skew, margin = s1.entry(ramp_track(r, 0.0, 0.0), r)
        assert abs(skew) < 0.1 and abs(margin - (s1.footprint(r)[3] / 2 - 0.25)) < 0.002, (r["name"], skew, margin)


def test_a_skewed_entry_off_the_centre_line_reports_its_angle_and_its_least_margin():
    # 0.20 m off centre, 11 deg towards the centre. The body's side is a line 0.25 m beside the track;
    # it is nearest the edge where it meets the foot, and the front gets there before base_link does.
    r = RAMPS[1]
    skew, margin = s1.entry(ramp_track(r, 0.20, 11.0), r)
    want = s1.footprint(r)[3] / 2 - 0.20 - 0.25 / math.cos(math.radians(11.0))
    assert abs(skew - 11.0) < 0.1 and abs(margin - want) < 0.004, (skew, margin, want)


def test_a_side_past_the_edge_of_the_ramp_gives_a_margin_below_zero():
    r = RAMPS[1]
    _, margin = s1.entry(ramp_track(r, 0.30, 0.0), r)
    assert abs(margin - (s1.footprint(r)[3] / 2 - 0.55)) < 0.002 and margin < 0, margin


def test_a_drive_that_stops_before_the_foot_has_no_entry():
    assert s1.entry(ramp_track(RAMPS[1], 0.0, 0.0)[:3], RAMPS[1]) is None


def test_the_table_of_the_drives_has_the_entry_of_the_ramp_the_centre_crossed():
    drive = ramp_track(RAMPS[1], 0.20, 11.0), None, np.zeros((0, 2)), np.zeros((0, 7)), None
    keep, s1.read_drive = s1.read_drive, lambda bag: drive
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rows, _ = s1.drives_table(["ramp_x_s1_G_01"], RAMPS)
    finally:
        s1.read_drive = keep
    assert rows[0]["centre"] == RAMPS[1]["name"] and abs(float(rows[0]["entry_skew_deg"]) - 11.0) < 0.1, rows[0]
    want = s1.footprint(RAMPS[1])[3] / 2 - 0.20 - 0.25 / math.cos(math.radians(11.0))
    assert abs(float(rows[0]["side_margin_m"]) - want) < 0.006 and "side_margin_m" in s1.DRIVE_COLUMNS, (rows[0], want)


def test_the_margin_is_taken_at_the_corners_of_the_body_not_beside_base_link():
    # Up the centre line, the body turned 10 deg off its track (as it is while it steers back onto
    # the line): its front corner on one side, 0.39 m ahead and 0.25 m out, is the nearest to an edge.
    for r in RAMPS:
        track = ramp_track(r, 0.0, 0.0)
        track[:, 2] += math.radians(10.0)
        d = math.radians(10.0)
        _, margin = s1.entry(track, r)
        want = s1.footprint(r)[3] / 2 - (0.39 * math.sin(d) + 0.25 * math.cos(d))
        assert abs(margin - want) < 0.003, (r["name"], margin, want)


def band_grid(occ_value, x0=1.0, x1=2.0, res=0.1):
    """A 0.1 m grid over x 0..3, y 0..1, free but for cells x0 <= x < x1 at occupancy occ_value."""
    occ = np.zeros((10, 30), dtype=np.int64)
    occ[:, int(round(x0 / res)):int(round(x1 / res))] = occ_value
    return occ, (0.0, 0.0)


def test_the_price_of_a_path_is_what_navfn_adds_over_free_floor_in_metres():
    # occupancy 40: StaticLayer int(40 / 100 * 254) = 101, NavFn floor(50 + 0.8 * 101) = 130 per cell,
    # 80 above a free cell's 50, so 1 m of it costs as much as 1.6 m more of free floor
    occ, org = band_grid(40)
    path = np.c_[np.linspace(0.05, 2.95, 30), np.full(30, 0.55)]
    assert abs(s1.path_price(path, occ, org) - 1.6) < 0.02, s1.path_price(path, occ, org)


def test_free_floor_costs_nothing_and_a_lethal_cell_has_no_price():
    occ, org = band_grid(0)
    path = np.c_[np.linspace(0.05, 2.95, 30), np.full(30, 0.55)]
    assert s1.path_price(path, occ, org) == 0.0
    occ, org = band_grid(100)
    assert math.isnan(s1.path_price(path, occ, org))


def test_the_table_of_the_drives_prices_each_drive_on_the_grid_given():
    occ, org = band_grid(40)
    pose = np.c_[np.linspace(0.05, 2.95, 30), np.full(30, 0.55), np.zeros(30)]
    drive = pose, None, np.zeros((0, 2)), np.zeros((0, 7)), None
    keep, s1.read_drive = s1.read_drive, lambda bag: drive
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rows, _ = s1.drives_table(["ramp_x_s1_G_01"], RAMPS, (occ, org))
    finally:
        s1.read_drive = keep
    assert abs(float(rows[0]["cost_G_m"]) - 1.6) < 0.02 and "cost_G_m" in s1.DRIVE_COLUMNS, rows[0]


def test_the_costmap_of_a_drive_is_the_last_one_published_before_the_robot_moves():
    from types import SimpleNamespace as NS

    def grid(v):
        return NS(info=NS(width=3, height=2, resolution=0.1, origin=NS(position=NS(x=-1.0, y=2.0))), data=[v] * 6)

    def twist(v):
        return NS(linear=NS(x=v), angular=NS(z=0.0))

    msgs = [("/global_costmap/costmap", None, grid(1), 1e9), ("/global_costmap/costmap", None, grid(2), 2e9),
            ("/cmd_vel", None, twist(0.0), 2.5e9), ("/cmd_vel", None, twist(0.2), 3e9),
            ("/global_costmap/costmap", None, grid(3), 4e9)]
    keep, s1.rc.bag_messages = s1.rc.bag_messages, lambda bag, topics: iter(msgs[::-1])   # any order
    try:
        cm, org, res = s1.read_costmap("ramp_x_s1_G_01")
    finally:
        s1.rc.bag_messages = keep
    assert cm.shape == (2, 3) and (cm == 2).all() and org == (-1.0, 2.0) and res == 0.1, (cm, org, res)


def test_a_climb_is_measured_from_where_the_pitch_last_rose_through_1_deg_before_its_peak():
    d = np.linspace(0.0, 3.0, 301)                  # 0.01 m per sample
    p = np.zeros_like(d)
    p[20:25] = 1.5                                  # a bump on the floor, before the ramp
    p[100:180] = 6.0                                # the ramp, from d = 1.00 m
    p[130] = 6.5                                    # its peak
    x = s1.from_the_foot(d, p)
    assert abs(x[99]) < 1e-9 and abs(x[100] - 0.01) < 1e-9 and abs(x[0] + 0.99) < 1e-9, x[[0, 99, 100]]


def test_csv_has_one_row_per_drive():
    rows = [dict(drive="ramp_x_s1_G_01", cond="G", centre="1:12"),
            dict(drive="ramp_x_s1_B50_02", cond="B50", centre="12 deg")]
    with tempfile.TemporaryDirectory() as d:
        s1.write_drives(rows, os.path.join(d, "drives.csv"))
        with open(os.path.join(d, "drives.csv"), encoding="utf-8") as f:
            got = list(csv.DictReader(f))
    assert [r["drive"] for r in got] == ["ramp_x_s1_G_01", "ramp_x_s1_B50_02"], got
    assert got[1]["centre"] == "12 deg" and set(s1.DRIVE_COLUMNS) == set(got[0]), got


if __name__ == "__main__":
    bad = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:      # every check runs, so one failure does not hide the rest
                bad += 1
                print("FAIL", name, "-", type(e).__name__, str(e)[:150])
    raise SystemExit(bad)
