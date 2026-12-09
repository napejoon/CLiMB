#!/usr/bin/env python3
"""theta_max for the cost from the robot's own drive: the steepest slope its motors can climb at
constant speed, with the same climbing force F(theta) = sin(theta) + C_rr cos(theta) the cost uses.
Replaces an earlier tilt-board fit (not in this release), 22 Nov 2026.

    python3 sim/tools/force_limit.py --torque 5.5 --torque-note "ZLLG65-ASM250-L rated, datasheet" \\
        --mass 42 --c-rr 0.03 --c-rr-note "pull test on lab floor" --out limit.json
    python3 sim/tools/force_limit.py --check

Torque limit:   n tau / r = m g F(theta)            ->  F(theta_max) = n tau / (m g r)
Traction limit: (only with --mu) the drive wheels slip once m g F(theta) > mu w m g cos(theta)
                                                    ->  tan(theta_max) = mu w - C_rr
theta_max is the lower of the two. Give the motor's continuous (rated) torque, not its peak: the
robot must also hold and restart on the slope, and a 6 m ramp takes 30 s at 0.20 m/s.
The output is FEAS for run_trials.sh / run_drive.sh / cost_map_node (geometry.Params.from_fit).
"""
import argparse
import json
import math
import sys

G = 9.81
WHEEL_RADIUS = 0.08255      # m, the robot's firmware; the paper uses 0.0865 from the maker's drawing (--wheel-radius)
FREE_DEG = math.degrees(math.atan(1 / 12))


def theta_torque(motors, torque, mass, radius, c_rr):
    a = motors * torque / (mass * G * radius)     # force the motors give, per unit weight
    k = math.hypot(1.0, c_rr)                     # sin t + c cos t = k sin(t + atan c)
    return 90.0 if a >= k else math.degrees(math.asin(a / k) - math.atan(c_rr))


def theta_traction(mu, drive_load, c_rr):
    return math.degrees(math.atan(mu * drive_load - c_rr))


def check():
    # no rolling resistance: the torque limit is plain asin(n tau / m g r)
    tau = math.sin(math.radians(10)) * 30 * G * 0.1 / 2
    assert abs(theta_torque(2, tau, 30, 0.1, 0.0) - 10) < 1e-9
    # with rolling resistance, F at the limit equals the force the motors give
    t = math.radians(theta_torque(2, 5.5, 42, WHEEL_RADIUS, 0.03))
    assert abs(math.sin(t) + 0.03 * math.cos(t) - 2 * 5.5 / (42 * G * WHEEL_RADIUS)) < 1e-9
    assert theta_torque(2, 100, 10, 0.1, 0.02) == 90.0
    assert abs(theta_traction(0.6, 1.0, 0.0) - math.degrees(math.atan(0.6))) < 1e-12
    print("force_limit check ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="run the self-check and stop")
    ap.add_argument("--torque", type=float, help="continuous (rated) torque per drive motor, N m")
    ap.add_argument("--torque-note", default="", help="where the torque comes from (datasheet, model)")
    ap.add_argument("--motors", type=int, default=2)
    ap.add_argument("--mass", type=float, help="robot mass with its payload, kg (weighed)")
    ap.add_argument("--wheel-radius", type=float, default=WHEEL_RADIUS, help="m")
    ap.add_argument("--c-rr", type=float, help="rolling resistance coefficient (measured)")
    ap.add_argument("--c-rr-note", default="")
    ap.add_argument("--mu", type=float, help="tyre-floor friction coefficient, if measured")
    # ponytail: the load share is taken flat; on the slope it moves rearward. Measure it on the
    # slope (scale under the drive wheels) if casters carry much of the weight.
    ap.add_argument("--drive-load", type=float, default=1.0,
                    help="share of the weight on the drive wheels (< 1 with casters)")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.check:
        return check()
    for k in ("torque", "mass", "c_rr"):
        if getattr(a, k) is None:
            ap.error(f"--{k.replace('_', '-')} is needed: theta_max must come from measured values")
    if not 0.0 <= a.c_rr < 0.3 or a.mass <= 0 or a.torque <= 0:
        ap.error("implausible input")
    t_tq = theta_torque(a.motors, a.torque, a.mass, a.wheel_radius, a.c_rr)
    t_tr = theta_traction(a.mu, a.drive_load, a.c_rr) if a.mu is not None else None
    limit = "traction" if t_tr is not None and t_tr < t_tq else "torque"
    res = {"source": "force_limit", "theta_max_deg": min(t_tq, t_tr if t_tr is not None else 90.0),
           "limit": limit, "theta_torque_deg": t_tq, "theta_traction_deg": t_tr,
           "torque_nm": a.torque, "torque_note": a.torque_note, "motors": a.motors, "mass_kg": a.mass,
           "wheel_radius_m": a.wheel_radius, "c_rr": a.c_rr, "c_rr_note": a.c_rr_note,
           "mu": a.mu, "drive_load": a.drive_load}
    print(f"theta_max = {res['theta_max_deg']:.2f} deg ({limit} limit) · torque {t_tq:.2f} deg"
          + (f" · traction {t_tr:.2f} deg" if t_tr is not None else ""))
    if res["theta_max_deg"] <= FREE_DEG:
        print("!! theta_max is not above 1:12: the cost cannot be built (Params.from_fit refuses it)")
        return 2
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
