#!/usr/bin/env python3
"""Slope map and graded cost from a FAST-LIO point cloud map (.pcd).

Offline, no ROS. The same slope and cost as the sim (ramp_sim/geometry.py),
but the elevation comes from a real map instead of a known ramp shape.

  python3 pcd_slope.py surapat2_ramp.pcd --crop -40 15 -15 25 --out slope.png
  python3 pcd_slope.py surapat2_ramp.pcd --crop -40 15 -15 25 \
      --level -24 -15 -8 6 --strip -15.5 -7 1.5 3.5
  python3 pcd_slope.py --selftest

Pipeline: points below --zmax -> lowest point per cell (floor under trees and
tables) -> 5x5 nan-median (drops stray points) -> slope = arctan|grad z| ->
climbing-force cost (4.76 deg free, 18 deg veto) -> occupancy 0..100 (100 = veto).

ponytail: slope term only. Step and roughness need a denser floor than the
saved FAST-LIO maps have (about 18 % of cells hold a floor point), so they
would flag every hole edge. Add them once the map is recorded for this.
"""
import argparse
import math
import os
import sys

import numpy as np
from scipy.ndimage import generic_filter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "ramp_sim"))
from ramp_sim import geometry  # noqa: E402  one cost definition


def load_pcd(path):
    with open(path, "rb") as f:
        hdr = {}
        while True:
            k, *v = f.readline().decode().split()
            hdr[k] = v
            if k == "DATA":
                break
        if hdr["DATA"] != ["binary"] or hdr["FIELDS"][:3] != ["x", "y", "z"] \
                or set(hdr["TYPE"]) != {"F"} or set(hdr["SIZE"]) != {"4"}:
            sys.exit(f"{path}: need binary float32 x y z ..., got {hdr}")
        n, nf = int(hdr["POINTS"][0]), len(hdr["FIELDS"])
        return np.frombuffer(f.read(n * nf * 4), np.float32).reshape(n, nf)[:, :3].astype(float)


def fit_plane(P):
    """z = a x + b y + c, refit twice without 2.5-sigma outliers."""
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    z = P[:, 2]
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(A, z, rcond=None)
        r = z - A @ coef
        keep = np.abs(r) < 2.5 * r.std() + 1e-9
        A, z = A[keep], z[keep]
    return coef, r[keep].std()


def level(P, box):
    """FAST-LIO's map frame is the first IMU pose, not gravity. Rotate so a
    region the user knows is flat becomes flat.

    ponytail: trusts that the box really is flat. Building floors often fall
    ~1 % for drainage (~0.6 deg), and on surapat2_ramp this step alone moves
    the ramp from 6.5 to 7.6 deg. Decided 2026-09-26: for the real pipeline,
    take vertical from the IMU gravity vector while the robot stands still at
    startup, or check the reference floor with a digital level first.
    """
    x0, x1, y0, y1 = box
    Q = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)]
    Q = Q[Q[:, 2] < np.percentile(Q[:, 2], 5) + 0.25]      # floor, not walls or ceiling
    (a, b, _), sd = fit_plane(Q)
    n = np.array([-a, -b, 1.0]) / math.hypot(a, b, 1.0)
    ax = np.cross(n, [0, 0, 1.0])
    s, c = np.linalg.norm(ax), n[2]
    if s < 1e-9:
        return P, 0.0
    k = ax / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + s * K + (1 - c) * K @ K                  # Rodrigues, n -> +z
    print(f"level: flat box tilted {math.degrees(math.atan(math.hypot(a, b))):.2f} deg "
          f"(resid {sd * 100:.1f} cm, {len(Q)} pts), rotated out")
    return P @ R.T, math.degrees(math.atan(math.hypot(a, b)))


def floor_grid(P, res):
    org = P[:, :2].min(0)
    ij = np.floor((P[:, :2] - org) / res).astype(int)
    shape = ij.max(0) + 1
    flat = ij[:, 0] * shape[1] + ij[:, 1]
    # ponytail: min z per cell. Stray points below the floor (glass, wet floor)
    # make fake pits; the 5x5 median only partly hides them. Decided 2026-09-26:
    # switch to the 5th percentile per cell (as --strip does) for the real pipeline.
    z = np.full(shape[0] * shape[1], np.inf)
    np.minimum.at(z, flat, P[:, 2])
    z = np.where(np.isfinite(z), z, np.nan).reshape(shape)
    return z, org


def slope_deg(Z, res):
    Zm = generic_filter(Z, np.nanmedian, size=5, mode="nearest")
    gx, gy = np.gradient(Zm, res)
    return Zm, np.degrees(np.arctan(np.hypot(gx, gy)))


PARAMS = geometry.Params()     # --limit swaps in Steve's measured theta_max and C_rr


def graded_occ(slope):
    """ramp_sim.geometry.graded_occ for slope in degrees, no step or roughness, 0..100."""
    s = np.radians(slope)
    zero = np.zeros_like(s)
    return geometry.graded_occ(zero, s, zero, PARAMS)


def strip_profile(P, box, step=0.5, full=False):
    """Floor height along x inside a strip, then one line through it. Returns the angle in
    degrees, or with full=True (angle, bin centres, floor heights, slope a, intercept b)."""
    x0, x1, y0, y1 = box
    S = P[(P[:, 0] >= x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)]
    xs = np.arange(x0, x1, step)
    zs = np.array([np.percentile(c[:, 2], 5) if len(c) >= 3 else np.nan
                   for c in (S[(S[:, 0] >= x) & (S[:, 0] < x + step)] for x in xs)])
    ok = np.isfinite(zs)
    if ok.sum() < 3:
        sys.exit("strip: fewer than 3 bins with points")
    a, b = np.polyfit(xs[ok] + step / 2, zs[ok], 1)
    r = zs[ok] - (a * (xs[ok] + step / 2) + b)
    print(f"strip x {x0}..{x1} y {y0}..{y1}: {ok.sum()}/{len(xs)} bins with floor, "
          f"rise {zs[ok][-1] - zs[ok][0]:+.2f} m over {xs[ok][-1] - xs[ok][0]:.1f} m")
    print(f"  slope {math.degrees(math.atan(abs(a))):.2f} deg = 1:{1 / abs(a):.1f}, "
          f"resid {r.std() * 100:.1f} cm -> occupancy {graded_occ(np.array([math.degrees(math.atan(abs(a)))]))[0]:.0f}")
    deg = math.degrees(math.atan(abs(a)))
    return (deg, xs[ok] + step / 2, zs[ok], a, b) if full else deg


def selftest():
    """A 6 deg ramp between two flat floors, 3 cm noise, 1.5 m lower, tilted
    1 deg the way FAST-LIO would leave it. Must come back as 6 +- 0.3 deg."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-10, 10, 200000)
    y = rng.uniform(-3, 3, 200000)
    z = np.clip(x * math.tan(math.radians(6)), -0.75, 0.75) + rng.normal(0, 0.03, x.size)
    z += x * math.tan(math.radians(1))                       # map tilt
    P = np.c_[x, y, z]
    P, tilt = level(P, (-10, -8, -3, 3))
    got = strip_profile(P, (-6, 6, -1, 1))
    assert abs(tilt - 1) < 0.2, tilt
    assert abs(got - 6) < 0.3, got
    Z, _ = floor_grid(P, 0.2)
    _, s = slope_deg(Z, 0.2)
    mid = np.nanmedian(s[45:55, 10:20])
    assert abs(mid - 6) < 1.0, mid

    # cost: free up to 1:12, rises with slope, never 100 unless vetoed
    occ = graded_occ(np.array([0.0, 4.76, 6, 8, 12, 16, 17.99, 18.1, 25]))  # slope_max is 0.3142 rad = 18.002 deg
    assert occ[0] == occ[1] == 0, occ
    assert np.all(np.diff(occ[1:7]) > 0) and occ[6] <= 99, occ
    assert occ[7] == occ[8] == 100, occ
    assert np.isnan(graded_occ(np.array([np.nan])))[0]
    # the force curve stays within 0.01 of the old straight line in this range
    p = geometry.Params()
    lin = np.clip((np.radians([8, 12, 16]) - p.slope_free) / (p.slope_max - p.slope_free), 0, 1)
    assert np.all(np.abs(geometry.slope_cost01(np.radians([8, 12, 16]), p) - lin) < 0.01)
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pcd", nargs="?")
    ap.add_argument("--res", type=float, default=0.2)
    ap.add_argument("--zmax", type=float, default=0.2, help="drop points above this (ceilings, walls)")
    ap.add_argument("--crop", type=float, nargs=4, metavar=("X0", "X1", "Y0", "Y1"))
    ap.add_argument("--level", type=float, nargs=4, metavar=("X0", "X1", "Y0", "Y1"),
                    help="a region known to be flat; rotate the map so it is")
    ap.add_argument("--strip", type=float, nargs=4, metavar=("X0", "X1", "Y0", "Y1"),
                    help="measure one ramp: floor profile along x inside this box")
    ap.add_argument("--yaw", type=float, metavar="DEG",
                    help="rotate the levelled map by -DEG about z so a ramp heading DEG runs along +x; "
                         "--crop and --strip are then in the rotated frame")
    ap.add_argument("--inclinometer", type=float, metavar="DEG",
                    help="the ramp's angle measured on it: prints map slope minus this")
    ap.add_argument("--limit", help="force_limit.py JSON: cost with the measured theta_max and C_rr")
    ap.add_argument("--out", help="write elevation / slope / cost png")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.pcd:
        ap.error("need a .pcd or --selftest")
    if a.limit:
        global PARAMS
        PARAMS = geometry.Params.from_fit(a.limit)
        print(f"theta_max {math.degrees(PARAMS.slope_max):.2f} deg, C_rr {PARAMS.c_rr:.3f} from {a.limit}")

    P = load_pcd(a.pcd)
    print(f"{a.pcd}: {len(P)} pts")
    if a.level:
        P, _ = level(P, a.level)
    if a.yaw:
        c, s = math.cos(math.radians(-a.yaw)), math.sin(math.radians(-a.yaw))
        P = np.c_[c * P[:, 0] - s * P[:, 1], s * P[:, 0] + c * P[:, 1], P[:, 2]]
        print(f"rotated by {-a.yaw:+.1f} deg: a ramp heading {a.yaw:g} deg now runs along +x")
    if a.crop:
        x0, x1, y0, y1 = a.crop
        P = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)]
    # ponytail: one global height cut, in FAST-LIO's frame (0 = LiDAR height at
    # startup, not the floor). It keeps roofs from becoming "floor" in cells whose
    # floor was never seen. Fails on a multi-level campus: ground above +zmax gets
    # cut, low roofs over a lower level survive. Decided 2026-09-26: for the real
    # pipeline, cut relative to local ground, e.g. keep points within ~0.5 m above
    # the robot's driven trajectory.
    P = P[P[:, 2] < a.zmax]
    if a.strip:
        got = strip_profile(P, a.strip)
        if a.inclinometer is not None:
            print(f"  map {got:.2f} deg - inclinometer {a.inclinometer:.2f} deg = {got - a.inclinometer:+.2f} deg")

    Z, org = floor_grid(P, a.res)
    Zm, slope = slope_deg(Z, a.res)
    seen = np.isfinite(Z) & np.isfinite(slope)
    s = slope[seen]
    print(f"cells with floor {seen.mean() * 100:.0f} %  slope median {np.median(s):.1f} deg")
    for lo, hi in [(0, 4.76), (4.76, 10), (10, 18), (18, 90)]:
        print(f"  {lo:5.2f}-{hi:5.2f} deg: {np.mean((s >= lo) & (s < hi)) * 100:5.1f} %")

    if a.out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ext = [org[1], org[1] + Z.shape[1] * a.res, org[0] + Z.shape[0] * a.res, org[0]]
        fig, ax = plt.subplots(1, 3, figsize=(21, 8))
        for x, img, kw, lab in [
                (ax[0], Zm, dict(cmap="terrain"), "floor z (m)"),
                (ax[1], np.where(seen, slope, np.nan), dict(cmap="inferno", vmin=0, vmax=20), "slope (deg)"),
                (ax[2], np.where(seen, graded_occ(slope), np.nan), dict(cmap="RdYlGn_r", vmin=0, vmax=100),
                 "occupancy 0-100 (4.76 free, 18 veto)")]:
            fig.colorbar(x.imshow(img, extent=ext, **kw), ax=x, label=lab)
            x.set_aspect("equal"); x.set_xlabel("y (m)"); x.set_ylabel("x (m)")
        fig.tight_layout()
        fig.savefig(a.out, dpi=80)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
