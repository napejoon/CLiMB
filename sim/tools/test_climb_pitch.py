#!/usr/bin/env python3
"""climb_pitch.py: where a climb's rest is taken, and which signal its time on the ramp comes from.

    python3 sim/tools/test_climb_pitch.py        (or pytest sim/tools/test_climb_pitch.py)

The case is the first real climb, ramp_20261208_climb_A_01: the robot drove 3 s on the level floor
before the ramp and 4 s after it. The gyro does not see a straight drive, so the tool took its
"rest" in the middle of it and reported 2.63 deg of drift and 15.0 s on the ramp (true: 0.07 and 5.0).
"""
import numpy as np

import climb_pitch as cp

THETA, SETTLE = 5.3, 0.3            # deg: the ramp, and how far the nose comes up as the robot starts to drive
T0 = 1.7e9                          # s: the bags' stamps are wall-clock times
INCL = {"1:12": 5.33, "12 deg": 12.3}


def drive():
    """A climb with 3 s of straight driving on the level floor before and after the ramp."""
    return cp.synth(THETA, approach=3.0, settle_deg=SETTLE)


def test_the_start_and_the_stop_of_a_drive_are_read_from_its_positions():
    t = np.arange(0, 10, 0.02)
    x = 0.2 * np.clip(t - 2.0, 0, 5.0)                  # drives from 2 s to 7 s
    go, stop = cp.moving_span(t, np.c_[x, 0 * x])
    assert 2.0 <= go < 2.1 and 6.9 < stop <= 7.0, (go, stop)
    assert cp.moving_span(t, np.zeros((len(t), 2))) is None


def test_the_gyro_alone_takes_a_slow_straight_drive_for_rest():
    # the fault itself, kept so the next test's data is known to bite
    t, gyro, acc, *_ = drive()
    p, _, drift, _, _ = cp.imu_pitch(t, gyro, acc)
    assert abs(p.max() - (THETA + SETTLE)) > 0.3 and drift > 0.5, (p.max(), drift)


def test_with_the_wheels_start_and_stop_the_rest_is_taken_while_the_robot_stands():
    t, gyro, acc, to, pos, _ = drive()
    p, rest, drift, moved, _ = cp.imu_pitch(t, gyro, acc, cp.moving_span(to, pos[:, :2]))
    assert moved and rest > 1.5, (moved, rest)
    assert abs(p.max() - (THETA + SETTLE)) < 0.15, p.max()
    assert drift is not None and drift < 0.3, drift
    assert 3.0 < cp.time_above(t, p) < 4.5, cp.time_above(t, p)


def analysed(lio_stuck=False, wheels=True, **kw):
    """The row analyse() gives for the drive, read_bag replaced. With lio_stuck FAST-LIO never leaves
    its first pose: the worst case of what it did in the ten climbs of 8 Dec 2026, where it stood
    still for up to 0.5 s and then jumped up to 166 mm while the wheels turned evenly."""
    t, gyro, acc, to, pos, quat = drive()
    if lio_stuck:
        pos, quat = np.tile(pos[0], (len(to), 1)), np.tile(quat[0], (len(to), 1))
    keep, cp.read_bag = cp.read_bag, lambda bag: (np.c_[t + T0, gyro, acc], np.c_[to + T0, pos, quat],
                                                 np.c_[to + T0, drive()[4][:, :2]] if wheels else None)
    try:
        return cp.analyse("ramp_20261208_climb_A_01", INCL, **kw)
    finally:
        cp.read_bag = keep


def climb_profile(length=0.80, wheelbase=0.26):
    """Pitch against the distance rolled, shaped as the real climbs are: level, a step up as the casters
    meet the foot 0.50 m in, a rise to 9 deg while the drive wheels are still on the floor, 4 to 6 deg
    (mean 5) with both axles on the board, 8 deg once the casters are past the top, level again."""
    s = np.arange(0, 2.0, 0.001)
    on = s - 0.50
    both = 5.0 + np.sin((on - wheelbase) / (length - wheelbase) * 2 * np.pi)
    p = np.where(on < 0, 0.1, np.where(on < wheelbase, 1.2 + 7.8 * on / wheelbase,
                                       np.where(on <= length, both, np.where(on < length + wheelbase, 8.0, 0.0))))
    return s, p


def test_the_pitch_with_both_axles_on_the_board_leaves_out_the_way_on_and_the_way_off():
    s, p = climb_profile()
    mean, lo, hi = cp.board_pitch(s, p, 0.80)
    assert abs(mean - 5.0) < 0.05 and abs(lo - 4.0) < 0.05 and abs(hi - 6.0) < 0.05, (mean, lo, hi)


def test_a_drive_that_meets_no_ramp_has_no_pitch_on_a_board():
    s, p = climb_profile()
    assert cp.board_pitch(s, 0 * p + 0.2, 0.80) is None


def test_a_board_shorter_than_the_wheelbase_never_carries_both_axles():
    s, p = climb_profile()
    assert cp.board_pitch(s, p, 0.20) is None


def test_a_climb_reports_the_pitch_with_both_axles_on_the_board():
    # the synthetic ramp holds its angle 0.40 m: a board 0.50 m long puts the stretch inside the hold
    row = analysed(run={"1:12": 0.50})
    assert abs(float(row["board_mean_deg"]) - (THETA + SETTLE)) < 0.15, row
    assert float(row["board_min_deg"]) <= float(row["board_mean_deg"]) <= float(row["board_max_deg"]), row
    assert float(row["board_max_deg"]) <= float(row["angle_imu_deg"]) + 0.005, row


def test_without_wheel_odometry_there_is_no_distance_and_no_pitch_on_the_board():
    row = analysed(wheels=False, run={"1:12": 0.50})
    assert not row.get("board_mean_deg"), row


def test_a_bag_with_wheel_odometry_takes_its_rest_from_it():
    row = analysed()
    assert abs(float(row["angle_imu_deg"]) - (THETA + SETTLE)) < 0.15, row
    assert float(row["imu_drift_deg"]) < 0.3 and abs(float(row["angle_lio_deg"]) - (THETA + SETTLE)) < 0.1, row


def test_the_time_on_the_ramp_is_the_gyros_however_fast_lio_steps():
    # 200 samples a second against FAST-LIO's 10 that stand still and jump: the gyro times the ramp
    row = analysed(lio_stuck=True)
    assert 3.0 < float(row["climb_time_s"]) < 4.5, row


if __name__ == "__main__":
    bad = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:      # every check runs, so one failure does not hide the rest
                bad += 1
                print("FAIL", name, "-", type(e).__name__, str(e)[:200])
    raise SystemExit(bad)
