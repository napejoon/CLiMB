"""Review item 25 (10 Dec 2026): peak pitch of each S1 drive, with a linear correction of the gyro drift.
climb_pitch.imu_pitch integrates the gyro from the rest before the drive. At the rest after the drive,
the integrated attitude is compared with gravity there; that pitch error is removed linearly in time,
from the first motion to the end rest. Prints raw and corrected peaks per bag and the median per condition.

  python3 pitch_drift.py TOOLS_DIR DRIVES_DIR   (TOOLS_DIR holds climb_pitch.py; DRIVES_DIR the ramp_* bags)
"""
import sys, os, glob, math
import numpy as np
sys.path.insert(0, sys.argv[1])
import climb_pitch as cp
rows = []
for bag in sorted(b for b in glob.glob(os.path.join(sys.argv[2], "ramp_*")) if not b.endswith("_void")):
    imu, odo, whl = cp.read_bag(bag)
    t = imu[:, 0]; gyro = imu[:, 1:4]; acc = imu[:, 4:7]
    span = cp.moving_span(whl[:, 0], whl[:, 1:3]) if whl is not None else None
    p, rest, drift, moved, g0 = cp.imu_pitch(t, gyro, acc, span)
    # redo the integration to keep R at the end rest
    still = cp.still_mask(t, gyro)
    if span is not None:
        still &= (t < span[0] - cp.SPAN_GUARD_S) | (t > span[1] + cp.SPAN_GUARD_S)
    first = int(np.argmax(~still)); last = len(t) - 1 - int(np.argmax(~still[::-1]))
    guard = int(0.2 / max(np.median(np.diff(t)), 1e-4))
    r1 = max(0, first - guard); r0 = r1
    while r0 > 0 and t[r1 - 1] - t[r0 - 1] < 2.0: r0 -= 1
    bias = gyro[r0:r1].mean(0)
    R = np.eye(3); Rs = [np.eye(3)] * len(t)
    for i in range(r1 + 1, len(t)):
        w = 0.5 * (gyro[i] + gyro[i - 1]) - bias
        R = R @ cp.exp_so3(w * (t[i] - t[i - 1])); Rs[i] = R
    e0 = last + guard
    ge = acc[e0:].mean(0); ge /= np.linalg.norm(ge)
    Re = Rs[e0]
    a = Re @ ge; b = g0
    ax = np.cross(a, b); s = np.linalg.norm(ax); ang = math.atan2(s, float(a @ b))
    Rc = cp.exp_so3(ax / s * ang) if s > 1e-12 else np.eye(3)
    err = cp.pitch_of(Re) - cp.pitch_of(Rc @ Re)
    ts, te = t[first], t[e0]
    frac = np.clip((t - ts) / (te - ts), 0, 1)
    pc = p - err * frac
    name = os.path.basename(bag)
    rows.append((name, p.max(), pc.max(), err, drift))
    print("%-28s raw %.2f  corrected %.2f  end-pitch error %+.2f  drift %.2f" % (name, p.max(), pc.max(), err, drift or float('nan')))
for cond in ("G", "B50"):
    v = [r[2] for r in rows if "_s1_%s_" % cond in r[0]]
    u = [r[1] for r in rows if "_s1_%s_" % cond in r[0]]
    print(cond, "raw median %.1f (%.1f-%.1f)" % (np.median(u), min(u), max(u)), "corrected median %.1f (%.1f-%.1f)" % (np.median(v), min(v), max(v)))