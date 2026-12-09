#!/usr/bin/env python3
"""Peak pitch on the two real ramps (check i) from the climb bags, written as the trials.csv
ramp_results.py reads.

    python3 sim/tools/climb_pitch.py BAG [BAG ...] --out trials.csv [--plot DIR]
    # fill outcome / fail_mode in trials.csv from the notes taken at the ramp, then
    python3 sim/tools/ramp_results.py trials.csv                 # -> results_ramps.tex
    python3 sim/tools/climb_pitch.py --check                     # synthetic self-test, no bag
    python3 sim/tools/climb_pitch.py --still BAG                 # IMU drift on a bag with no motion

One bag per drive straight up one ramp, named ramp_<date>_climb_<A|B>_<n> (TODO_TH.md item 8):
A = the 1:12 ramp, B = the 12 deg ramp. Record /Odometry /odom /livox/imu /tf_static, and start
recording at least 2 s before the robot moves: the zero is taken there.

Two pitch signals, each measured from the attitude the robot had on the lower floor before it
moved, so a LiDAR mounted a little off level does not matter:
  lio  /Odometry (FAST-LIO). Exists only when FAST-LIO runs during the drive; a bag recorded
       without it has none.
  imu  /livox/imu gyro, bias taken at rest, integrated. Works in either case. The accelerometer
       at rest before and after the drive checks the integration: imu_drift_deg is the angle
       between where gravity started and where the integrated attitude says it ended.
       "At rest" is where the wheels (/odom) stand: the gyro does not see a straight drive.
Pitch is the rotation about the robot's own left axis, nose up positive. livox_frame has no
rotation relative to base_link on Steve, so the IMU's x is the robot's forward.

The bag cannot say whether a climb passed. outcome and fail_mode come from the notes at the ramp
and are left empty (ramp_results.py does not count empty rows); rerunning keeps what was filled
in by hand. rise_lio_m (FAST-LIO height gained, the step is 0.069 m) helps check the notes.
climb_time_s is how long the pitch (the gyro's, FAST-LIO's without an IMU) stays above 1 deg. angle_incl_deg is the mean of the two
edges in the survey (ramps_20261207.json); the robot's line on the twisted 12 deg ramp is not known.

A peak is not the slope of a ramp: the body pitches with the chord between its two axles, over the lip at
the foot, the uneven board and the edge at the top. board_mean_deg / board_min_deg / board_max_deg are the
gyro's pitch over the stretch where both axles are on the board, by wheel distance (/odom): from the
wheelbase to the board's length on the ground after the casters met the foot. The mean is what compares
with a slope measured by hand. --plot also draws every run of a ramp against that distance (profile_A.png, profile_B.png).
"""
import argparse
import csv
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAMPS_JSON = os.path.join(HERE, "..", "..", "thesis", "experiments", "real_ramps", "ramps_20261207.json")
RAMP_OF = {"A": ("1:12", 4.76), "B": ("12 deg", 12.0)}   # letter -> survey name, ramp_results nominal
STEP_M = 0.069
# rad/s, 0.2 s mean of |gyro - gyro of the bag's first 0.5 s|: above it the robot is moving.
# ramp_20261207_p1 (robot still 60 s): bias 0.033 rad/s, after removing it the 0.2 s mean is
# 0.0027 median and 0.0031 max - so the bias must come off before any threshold.
GYRO_STILL = 0.02
# The gyro does not see a straight drive, so the wheels (/odom) say when the robot drove. Both are
# Claude's numbers: /odom does not change at all at rest, and the body rocks as it starts and stops.
MOVED_M = 0.005                     # m off the start or the end of the track that count as driving
SPAN_GUARD_S = 0.5                  # s kept out of the rest before the wheels start and after they stop
ON_RAMP_DEG = 1.0
# Drive axle to caster axle, the casters in front: the user's tape, 7 Dec 2026 ("about 26 cm"). The ten
# climbs of 8 Dec agree: the pitch dips as the drive wheels meet the foot 0.26 m after the casters did.
WHEELBASE_M = 0.26
CONTACT_DEG = 0.5                   # deg, Claude's: the casters are on the foot once the pitch passes it
COLUMNS = ["trial_id", "ramp", "angle_nominal_deg", "angle_incl_deg", "outcome", "fail_mode",
           "angle_lio_deg", "angle_imu_deg", "climb_time_s", "rise_lio_m", "imu_drift_deg",
           "imu_rest_s", "board_mean_deg", "board_min_deg", "board_max_deg", "notes"]
BY_HAND = ("outcome", "fail_mode", "notes")


# ── rotations ──────────────────────────────────────────────────────────────
def quat_to_R(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def exp_so3(v):
    th = float(np.linalg.norm(v))
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    if th < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + math.sin(th) / th * K + (1 - math.cos(th)) / th ** 2 * K @ K


def pitch_of(R):
    """Nose-up angle (deg) of a body attitude R expressed in the frame of the start attitude."""
    return math.degrees(math.asin(max(-1.0, min(1.0, R[2, 0]))))


# ── IMU ────────────────────────────────────────────────────────────────────
def still_mask(t, gyro):
    """True where the 0.2 s mean of |gyro - bias| is below GYRO_STILL, bias = the first 0.5 s."""
    g = np.linalg.norm(gyro - gyro[t - t[0] < 0.5].mean(0), axis=1)
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.005
    k = max(1, int(round(0.2 / dt)))
    sm = np.convolve(g, np.ones(k) / k, mode="same")
    return sm < GYRO_STILL


def moving_span(t, xy, eps=MOVED_M):
    """(s the track first is eps off its start, s it last is eps off its end); None if it never moved."""
    d0 = np.hypot(*(xy - xy[0]).T)
    if not (d0 > eps).any():
        return None
    d1 = np.hypot(*(xy - xy[-1]).T)
    return float(t[np.argmax(d0 > eps)]), float(t[len(t) - 1 - np.argmax(d1[::-1] > eps)])


def imu_pitch(t, gyro, acc, span=None):
    """Pitch trace (deg) from the gyro, zero and bias from the rest before the first motion.
    span = (s the wheels started, s they stopped) on t's clock, from moving_span: nothing between
    them counts as rest. Without it the gyro alone decides, and it takes a straight drive on a
    level floor for rest (ramp_20261208_climb_A_01: bias and zero taken while driving, 2.63 deg of
    drift reported where the true rests give 0.07).
    Returns (pitch, rest seconds used, drift deg or None, moved, gravity's up in the IMU frame at rest)."""
    still = still_mask(t, gyro)
    if span is not None:
        still &= (t < span[0] - SPAN_GUARD_S) | (t > span[1] + SPAN_GUARD_S)
    first_move = int(np.argmax(~still)) if (~still).any() else len(t)
    guard = int(0.2 / max(np.median(np.diff(t)), 1e-4))
    r1 = max(0, first_move - guard)
    r0 = r1
    while r0 > 0 and t[r1 - 1] - t[r0 - 1] < 2.0:      # up to 2 s of rest
        r0 -= 1
    if r1 - r0 < 10 or t[r1 - 1] - t[r0] < 0.5:
        raise ValueError("less than 0.5 s at rest before the robot moved: start the bag earlier")
    bias = gyro[r0:r1].mean(0)
    g0 = acc[r0:r1].mean(0)
    g0 /= np.linalg.norm(g0)
    R = np.eye(3)
    out = np.zeros(len(t))
    for i in range(r1, len(t)):
        if i > r1:
            w = 0.5 * (gyro[i] + gyro[i - 1]) - bias
            R = R @ exp_so3(w * (t[i] - t[i - 1]))
        out[i] = pitch_of(R)
    # rest at the end: does the integrated attitude put gravity where it started?
    drift = None
    if first_move < len(t):
        last_move = len(t) - 1 - int(np.argmax(~still[::-1]))
        e0 = last_move + guard
        if len(t) - e0 >= 10 and t[-1] - t[e0] >= 0.5:
            ge = acc[e0:].mean(0)
            ge /= np.linalg.norm(ge)
            drift = math.degrees(math.acos(max(-1.0, min(1.0, float((R @ ge) @ g0)))))
    return out, t[r1 - 1] - t[r0], drift, first_move < len(t), g0


# ── FAST-LIO ───────────────────────────────────────────────────────────────
def lio_pitch(t, pos, quat, up_body=None):
    """Pitch trace (deg) and height gained (m) from /Odometry, zero at the last pose before the
    robot had moved 2 cm. camera_init is the LiDAR's first frame, not level: height is measured
    along gravity from the IMU at rest (up_body), else along the LiDAR's z, which is off by the
    distance driven times the LiDAR's tilt (1 deg over 1.5 m is 26 mm)."""
    d0 = np.linalg.norm(pos - pos[0], axis=1)
    k = int(np.argmax(d0 > 0.02)) if (d0 > 0.02).any() else len(t)
    k = max(0, k - 1)
    R0 = quat_to_R(*quat[k])
    pitch = np.array([pitch_of(R0.T @ quat_to_R(*q)) for q in quat])
    pitch[:k] = 0.0
    up = R0 @ (up_body / np.linalg.norm(up_body)) if up_body is not None else R0[:, 2]
    dend = np.linalg.norm(pos - pos[-1], axis=1)
    j = len(t) - int(np.argmax(dend[::-1] > 0.02)) if (dend > 0.02).any() else 0
    rise = float((pos[j:].mean(0) - pos[k]) @ up)
    return pitch, rise


def time_above(t, p, deg=ON_RAMP_DEG):
    on = np.where(p > deg)[0]
    return float(t[on[-1]] - t[on[0]]) if len(on) else 0.0


def contact(p):
    """Index of the first sample with the casters on the foot of the ramp; None if the pitch never says so."""
    up = np.where(p > CONTACT_DEG)[0]
    return int(up[0]) if len(up) else None


def board_pitch(s, p, length, wheelbase=WHEELBASE_M):
    """(mean, lowest, highest) pitch (deg), per mm of travel, while both axles are on a board that is
    `length` m long on the ground: from `wheelbase` to `length` m of wheel distance s after the casters
    met its foot. Before that the drive wheels are still on the lower floor, after it the casters are on
    the upper one, and the pitch is not the board's. None if the casters never met a ramp, or the board
    is no longer than the wheelbase."""
    k = contact(p)
    if k is None or length <= wheelbase:
        return None
    on = np.arange(wheelbase, length, 0.001)
    both = np.interp(on, s[k:] - s[k], p[k:])
    return float(both.mean()), float(both.min()), float(both.max())


# ── bags ───────────────────────────────────────────────────────────────────
def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def read_bag(bag):
    """Rows of /livox/imu (s, gyro, acc), of /Odometry (s, position, quaternion) and of the wheel
    odometry /odom (s, x, y); None for a topic the bag lacks. /odom is timed by when it was
    recorded, moved onto the clock of the IMU's stamps."""
    sys.path.insert(0, HERE)
    import real_costmap as rc
    imu, odo, whl, late = [], [], [], []
    for topic, _, m, t_rec in rc.bag_messages(bag, ["/livox/imu", "/Odometry", "/odom"]):
        if topic == "/livox/imu":
            a, w = m.linear_acceleration, m.angular_velocity
            imu.append((stamp(m.header), w.x, w.y, w.z, a.x, a.y, a.z))
            late.append(t_rec * 1e-9 - stamp(m.header))
        elif topic == "/Odometry":
            p, q = m.pose.pose.position, m.pose.pose.orientation
            odo.append((stamp(m.header), p.x, p.y, p.z, q.x, q.y, q.z, q.w))
        else:
            whl.append((t_rec * 1e-9, m.pose.pose.position.x, m.pose.pose.position.y))
    imu = np.array(sorted(imu)) if imu else None
    odo = np.array(sorted(odo)) if odo else None
    whl = np.array(sorted(whl)) if whl else None
    if whl is not None and late:
        whl[:, 0] -= np.median(late)
    return imu, odo, whl


def ramp_letter(bag):
    m = re.search(r"climb_([AB])_", os.path.basename(os.path.normpath(bag)))
    if not m:
        raise SystemExit(f"{bag}: name must contain climb_A_ or climb_B_ (TODO_TH.md item 8)")
    return m.group(1)


def analyse(bag, incl, plot_dir=None, run=None, profiles=None):
    """One row of the table for a bag. run = {ramp name: the board's length on the ground, m} adds the
    pitch with both axles on the board; profiles, a dict, collects (trial, wheel distance, pitch) per ramp letter."""
    letter = ramp_letter(bag)
    name, nominal = RAMP_OF[letter]
    imu, odo, whl = read_bag(bag)
    row = dict(trial_id=os.path.basename(os.path.normpath(bag)), ramp=name, angle_nominal_deg=nominal,
               angle_incl_deg="%.2f" % incl[name])
    traces, up_body = {}, None
    if imu is not None and len(imu) > 50:
        t = imu[:, 0] - imu[0, 0]
        if whl is None:
            print(f"  {row['trial_id']}: no /odom - the rest is found by the gyro alone, which takes a "
                  "straight drive for rest", file=sys.stderr)
        span = moving_span(whl[:, 0] - imu[0, 0], whl[:, 1:3]) if whl is not None else None
        p, rest, drift, moved, up_body = imu_pitch(t, imu[:, 1:4], imu[:, 4:7], span)
        row.update(angle_imu_deg="%.2f" % p.max(), imu_rest_s="%.1f" % rest,
                   imu_drift_deg="" if drift is None else "%.2f" % drift, climb_time_s="%.1f" % time_above(t, p))
        traces["imu"] = (t, p)
        if whl is not None:                             # the pitch against the distance the wheels rolled
            s = np.interp(t, whl[:, 0] - imu[0, 0],
                          np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(whl[:, 1:3], axis=0).T))]))
            b = board_pitch(s, p, run[name]) if run and name in run else None
            if b:
                row.update(board_mean_deg="%.2f" % b[0], board_min_deg="%.2f" % b[1], board_max_deg="%.2f" % b[2])
            if profiles is not None:
                profiles.setdefault(letter, []).append((row["trial_id"], s, p))
        if not moved:
            print(f"  {row['trial_id']}: the IMU never saw the robot move", file=sys.stderr)
    else:
        print(f"  {row['trial_id']}: no /livox/imu", file=sys.stderr)
    if odo is not None and len(odo) > 5:
        t0 = imu[0, 0] if imu is not None else odo[0, 0]
        t = odo[:, 0] - t0
        p, rise = lio_pitch(t, odo[:, 1:4], odo[:, 4:8], up_body)
        row.update(angle_lio_deg="%.2f" % p.max(), rise_lio_m="%.3f" % rise)
        # the time on the ramp is the gyro's: in the ten climbs of 8 Dec 2026 FAST-LIO's pose stood still for
        # up to 0.5 s and then jumped up to 166 mm while the wheels turned evenly. FAST-LIO's only without an IMU.
        if "climb_time_s" not in row:
            row["climb_time_s"] = "%.1f" % time_above(t, p)
        traces["lio"] = (t, p)
    else:
        print(f"  {row['trial_id']}: no /Odometry (bringup was not mode:=fastlio, or mapping.launch.py "
              "was not running) - IMU only", file=sys.stderr)
    if plot_dir and traces:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 2.6))
        for k, (tt, pp) in traces.items():
            ax.plot(tt, pp, label=k, lw=1)
        ax.axhline(incl[name], color="k", ls=":", lw=0.8, label="ramp (survey mean)")
        ax.set_xlabel("s")
        ax.set_ylabel("pitch (deg)")
        ax.set_title(row["trial_id"], fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        os.makedirs(plot_dir, exist_ok=True)
        fig.savefig(os.path.join(plot_dir, row["trial_id"] + ".png"), dpi=110)
        plt.close(fig)
    return row


def survey_incl(path):
    with open(path, encoding="utf-8") as f:
        return {r["name"]: sum(r["angle_deg"]) / len(r["angle_deg"]) for r in json.load(f)["ramps"]}


def survey_run(path):
    """{ramp name: its length on the ground, m}: the taped length of the surface at the mean of its two edges' angles."""
    with open(path, encoding="utf-8") as f:
        return {r["name"]: r["length_m"] * math.cos(math.radians(sum(r["angle_deg"]) / len(r["angle_deg"])))
                for r in json.load(f)["ramps"]}


def plot_profiles(profiles, incl, run, plot_dir):
    """profile_<A|B>.png: the gyro's pitch of every run of a ramp against the wheel distance after the casters met its foot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(plot_dir, exist_ok=True)
    for letter, runs in sorted(profiles.items()):
        name = RAMP_OF[letter][0]
        fig, ax = plt.subplots(figsize=(6, 2.8))
        if run[name] > WHEELBASE_M:
            ax.axvspan(WHEELBASE_M, run[name], color="0.9", lw=0, label="both axles on the board")
        for trial, s, p in runs:
            k = contact(p)
            if k is not None:
                ax.plot(s - s[k], p, lw=0.9, label=trial.split("climb_")[-1])
        ax.axhline(incl[name], color="k", ls=":", lw=0.8, label="ramp (survey mean)")
        ax.set_xlim(-0.2, run[name] + WHEELBASE_M + 0.3)
        ax.set_xlabel("wheel distance after the casters meet the foot (m)")
        ax.set_ylabel("pitch (deg)")
        ax.legend(fontsize=6, frameon=False, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "profile_%s.png" % letter), dpi=150)
        plt.close(fig)


def write_csv(rows, out):
    kept = {}
    if os.path.exists(out):
        with open(out, encoding="utf-8-sig") as f:
            kept = {r["trial_id"]: r for r in csv.DictReader(f)}
    for r in rows:
        old = kept.get(r["trial_id"], {})
        for k in BY_HAND:
            if old.get(k):
                r[k] = old[k]
        kept[r["trial_id"]] = r
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for k in sorted(kept):
            w.writerow({c: kept[k].get(c, "") for c in COLUMNS})


# ── self-test ──────────────────────────────────────────────────────────────
def synth(theta_deg, yaw_rate=0.05, bias=(0.004, -0.006, 0.003), tilt_deg=1.5, hz=200.0, approach=0.0,
          settle_deg=0.0):
    """IMU and odometry of a robot that rests 3 s, climbs to theta over 1 s, holds 2 s, levels over
    1 s and rests 3 s, yawing slowly; LiDAR frame tilted tilt_deg on the floor and the odometry's
    world frame tilted as FAST-LIO's camera_init would be. With approach it also drives that many
    seconds on the level floor before and after the ramp, turning too slowly for the gyro to call
    it motion, its nose coming up settle_deg as it starts and down again as it stops."""
    e = np.cumsum([0, 3, approach, 1, 2, 1, approach, 3])     # rest, level, up, hold, down, level, rest
    t = np.arange(0, e[-1], 1 / hz)
    step = lambda lo, hi: 0.5 * (1 - np.cos(np.pi * np.clip((t - lo) / max(hi - lo, 1e-9), 0, 1)))   # smooth 0..1
    th = np.radians(theta_deg) * (step(e[2], e[3]) - step(e[4], e[5]))
    th += np.radians(settle_deg) * (step(e[1], e[2]) - step(e[5], e[6]))
    moving = (t >= e[1]) & (t < e[6])
    on_ramp = (t >= e[2]) & (t < e[5])
    psi = np.cumsum(np.where(on_ramp, yaw_rate, np.where(moving, 0.004, 0.0))) / hz
    Ry = lambda a: np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rz = lambda a: np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    mount = Ry(math.radians(tilt_deg))
    Rs = [Rz(p) @ Ry(-a) @ mount for p, a in zip(psi, th)]            # body (LiDAR) in gravity frame
    gyro = np.zeros((len(t), 3))
    for i in range(1, len(t)):
        dR = Rs[i - 1].T @ Rs[i]
        ang = math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2)))
        v = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        gyro[i] = (v / (2 * math.sin(ang)) * ang * hz) if ang > 1e-12 else 0.5 * v * hz
    rng = np.random.default_rng(0)
    gyro += np.array(bias) + rng.normal(0, 0.002, gyro.shape)
    acc = np.array([R.T @ np.array([0, 0, 1.0]) for R in Rs]) + rng.normal(0, 0.003, (len(t), 3))
    W = Ry(math.radians(2.0)) @ Rz(0.3)                               # camera_init vs gravity
    quat = []
    for R in Rs[::20]:
        M = W @ R
        w = math.sqrt(max(0.0, 1 + np.trace(M))) / 2
        quat.append(((M[2, 1] - M[1, 2]) / (4 * w), (M[0, 2] - M[2, 0]) / (4 * w), (M[1, 0] - M[0, 1]) / (4 * w), w))
    x = np.cumsum(np.where(moving, 0.2, 0.0)) / hz
    z = np.where(t >= e[4], STEP_M, 0.0)
    pos = np.array([W @ np.array([xx, 0, zz]) for xx, zz in zip(x, z)])[::20]
    return t, gyro, acc, t[::20], pos, np.array(quat)


def check():
    for want in (5.3, 12.3):
        t, gyro, acc, to, pos, quat = synth(want)
        p, rest, drift, moved, up = imu_pitch(t, gyro, acc)
        assert moved and rest > 1.5, (rest, moved)
        assert abs(p.max() - want) < 0.15, ("imu", p.max(), want)
        assert drift is not None and drift < 0.3, drift
        pl, rise = lio_pitch(to, pos, quat, up)
        assert abs(pl.max() - want) < 0.05, ("lio", pl.max(), want)
        assert abs(rise - STEP_M) < 0.005, rise
        _, rise_z = lio_pitch(to, pos, quat)             # without the IMU: off by tilt x distance
        assert abs(rise_z - STEP_M) > 0.015, rise_z
        assert 2.0 < time_above(t, p) < 4.2, time_above(t, p)
    try:                                         # moving from the first sample: refused
        t, gyro, acc, *_ = synth(5.0)
        imu_pitch(t[650:], gyro[650:], acc[650:])
        raise AssertionError("no rest accepted")
    except ValueError:
        pass
    print("climb_pitch check ok: imu within 0.15 deg, lio within 0.05 deg, rise within 5 mm")


def still(bag):
    imu = read_bag(bag)[0]
    t, gyro, acc = imu[:, 0] - imu[0, 0], imu[:, 1:4], imu[:, 4:7]
    k = int(np.searchsorted(t, 2.0))
    bias = gyro[:k].mean(0)
    R, worst = np.eye(3), 0.0
    for i in range(k + 1, len(t)):
        R = R @ exp_so3((0.5 * (gyro[i] + gyro[i - 1]) - bias) * (t[i] - t[i - 1]))
        worst = max(worst, abs(pitch_of(R)))
    sm = np.convolve(np.linalg.norm(gyro - bias, axis=1), np.ones(40) / 40, mode="valid")
    print(f"{os.path.basename(os.path.normpath(bag))}: {len(t)} IMU samples over {t[-1]:.1f} s "
          f"({len(t) / t[-1]:.0f} Hz) · |acc| {np.linalg.norm(acc, axis=1).mean():.3f} · bias "
          f"{np.round(bias, 4)} rad/s · 0.2 s |gyro - bias| max {sm.max():.4f} rad/s (moving above {GYRO_STILL}) · "
          f"pitch drift over the bag: worst {worst:.2f} deg, end {pitch_of(R):+.2f} deg")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bags", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--ramps", default=RAMPS_JSON)
    ap.add_argument("--plot", help="directory for one pitch-trace PNG per bag")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--still", action="store_true", help="IMU drift on bags where the robot does not move")
    a = ap.parse_args()
    if a.check:
        return check()
    if a.still:
        for b in a.bags:
            still(b)
        return 0
    if not a.bags or not a.out:
        ap.error("need BAG ... --out trials.csv (or --check)")
    incl, run = survey_incl(a.ramps), survey_run(a.ramps)
    rows, profiles = [], {}
    for b in a.bags:
        r = analyse(b, incl, a.plot, run, profiles)
        rows.append(r)
        print("%-34s %-7s lio %6s  imu %6s  (survey %s)  rise %6s m  on ramp %5s s  imu drift %5s deg"
              "  both axles on the board %5s (%s .. %s)"
              % (r["trial_id"], r["ramp"], r.get("angle_lio_deg", "--"), r.get("angle_imu_deg", "--"),
                 r["angle_incl_deg"], r.get("rise_lio_m", "--"), r.get("climb_time_s", "--"), r.get("imu_drift_deg", "--"),
                 r.get("board_mean_deg", "--"), r.get("board_min_deg", "--"), r.get("board_max_deg", "--")))
    if a.plot:
        plot_profiles(profiles, incl, run, a.plot)
    write_csv(rows, a.out)
    print("wrote", a.out, "- fill outcome (1 pass / 0 fail) and fail_mode from the notes, then ramp_results.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
