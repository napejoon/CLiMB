#!/usr/bin/env python3
"""ICAIIC 2027 reviews (25 Dec 2026): starts, sensitivity and other costs, all offline.

Nothing here is a new drive. Parts, each run in parallel over its cases:
  starts  real grids, goal of the drives: which ramp is cheaper from every free 0.1 m cell of the
          approach (x -3.0..4.0 m), under G and B50 (reviewer 2 item 4, reviewer 3 major 1)
  sens    the same under G with another theta_max (payload, traction, torque) or with an error in the
          map's slopes: the same error on both ramps, or adverse (1:12 reads steeper, 12 deg flatter)
          (reviewer 2 item 2, reviewer 3 major 2)
  scenes  the 30 simulated scenes with costs L, Lf, W and with other theta_free, planned with the
          NavFn potential of compare_costs; B50, B30 and G are checked against Nav2's own plans
          (reviewer 1 item 2, reviewer 2 item 1)

  python3 review_sensitivity.py SURVEY_NPZ REAL_RAMPS_DIR PLANNER_CSV OUT_DIR
"""
import contextlib
import csv
import io
import json
import math
import os
import sys
import tempfile
import types
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_costs as cc  # noqa: E402

g, rc, rpc, fig = cc.g, cc.rc, cc.rpc, cc.fig
CROP = (-8.0, 13.0, -5.0, 5.0)
SPLIT = math.radians(8.0)      # between the two ramps' slopes: which ramp a sloped cell belongs to
FLOOR = math.radians(2.0)      # cells flatter than this are floor and get no slope error
M, TAU, R_W, CRR, N = 30.62, 6.0, 0.0865, 0.0694, 2


def theta_torque(m=M, tau=TAU, crr=CRR):
    """theta_max of eq. (3): sin t + C_rr cos t = n tau / (m g r_w)."""
    f = N * tau / (m * 9.81 * R_W)
    return math.asin(f / math.hypot(1, crr)) - math.atan(crr)


def theta_traction(mu_eta, crr=CRR):
    return min(math.atan(mu_eta - crr), theta_torque(crr=crr))


def real_case(job):
    """One case on the real grid: S per ramp, margin at the taped start, and the margin over all starts."""
    label, mode, thr, tmax, d_gentle, d_steep, survey, rdir = job
    own = g.occupancy

    def err(s):
        return np.where(s < FLOOR, s, np.maximum(s + np.where(s < SPLIT, d_gentle, d_steep), 0.0))

    def occupancy(m, slope, step, rough, grade, p):
        p.slope_max = tmax
        return own(m, err(slope), step, rough, err(grade), p)

    v = os.path.join(rdir, "survey_20261207")
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        g.occupancy, rc.CONDITIONS = occupancy, (("X", mode, thr),)
        try:
            rc.cmd_cost(types.SimpleNamespace(elev=[survey], base=os.path.join(v, "floor0_map.yaml"),
                                              limit=os.path.join(rdir, "limit.json"), out=tmp,
                                              patch_only=False, png=None, view=None))
        finally:
            g.occupancy = own
        occ, origin = rc.read_base(os.path.join(tmp, "cost_X.yaml"))
    with open(os.path.join(rdir, "ramps_20261207.json"), encoding="utf-8") as f:
        ramps = {r["name"]: r for r in json.load(f)["ramps"]}
    r0, c0 = cc.to_rc(CROP[0], CROP[2], origin)
    r1, c1 = cc.to_rc(CROP[1], CROP[3], origin)
    box = (slice(max(r0, 0), r1), slice(max(c0, 0), c1))
    cm = cc.costmap(occ)
    nav, bare = cc.navfn_step(cm)[box], cc.navfn_step(rpc.static_cost(occ).astype(np.int64))[box]
    cm = cm[box]
    origin = (origin[0] + box[1].start * cc.RES, origin[1] + box[0].start * cc.RES)
    X, Y = cc.cell_xy(nav.shape, origin)
    block = {k: cc.ramp_mask(r, X, Y) for k, r in ramps.items()}
    S = [cc.ramp_price(bare, ramps[k], origin) for k in (cc.GENTLE, cc.STEEP)]
    goal = cc.to_rc(*cc.GOAL, origin)
    Jg, Js = (cc.navfn_potential(np.where(block[o], np.nan, nav), goal) for o in (cc.STEEP, cc.GENTLE))
    with np.errstate(invalid="ignore"):
        margin = (Js - Jg) / cc.FREE_M
    # starts: known cells where the robot's centre fits, before the ramps, with a way to the goal
    ok = (X >= -3.0) & (X <= 4.0) & (np.abs(Y) < 2.0) & (cm < 253) & np.isfinite(np.minimum(Jg, Js))
    m = margin[ok]
    return dict(case=label, theta_max=round(math.degrees(tmax), 1), S_1_12=round(S[0], 2), S_12deg=round(S[1], 2),
                margin_tape=round(float(margin[cc.to_rc(*cc.TAPE, origin)]), 2), starts=int(ok.sum()),
                share_1_12=round(100 * float((m > 0).mean()), 1), min_margin=round(float(m.min()), 2),
                max_margin=round(float(m.max()), 2), share_abs_under_0_10=round(100 * float((np.abs(m) < 0.10).mean()), 1),
                field=[(round(float(x), 2), round(float(y), 2), round(float(q), 3)) for x, y, q in zip(X[ok], Y[ok], m)])


SCENE_COSTS = (("B50", "binary", 0.5, None), ("B30", "binary", 0.3, None), ("G", "graded", None, None),
               ("L", "linear", None, None), ("Lf", "linear_free", None, None), ("W", "weighted", None, None),
               ("G 1:20", "graded", None, 20), ("G 1:10", "graded", None, 10), ("G 1:8", "graded", None, 8))


def scene_case(sid):
    """{cost: route} of one scene: NavFn potential on the 0.05 m grid, Nav2-style inflation (0.50 m, scale 5)."""
    cc.RES, cc.INFLATION_R, cc.SCALE, cc.INSCRIBED = g.RES, 0.50, 5.0, 0.215
    sc = g.SCENES[sid]
    X, Y, Z = g.build_elevation(sc)
    slope, step, rough, grade = g.terrain_layers(Z)
    extra = {"linear": cc.linear_occ, "linear_free": cc.linear_free_occ, "weighted": cc.weighted_occ}
    out = {}
    for name, mode, thr, free in SCENE_COSTS:
        p = g.Params()
        if free is not None:
            p.slope_free = math.atan(1 / free)
        if thr is not None:
            p.tc_thresh = thr
        occ = extra[mode](slope, step, rough, grade, p) if mode in extra else g.occupancy(mode, slope, step, rough, grade, p)
        nav = cc.navfn_step(cc.costmap(occ))
        s, t = g.world_to_rc(*sc.start, sc), g.world_to_rc(*g.goal_of(sc), sc)
        J = cc.navfn_potential(nav, t)
        if not np.isfinite(J[s]):
            out[name] = "no path"
            continue
        out[name] = g.route_of(sc, [(X[0, c], Y[r, 0]) for r, c in cc.descend(J, s)])
    return sid, out


def main():
    survey, rdir, planner_csv, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    t0 = theta_torque()
    assert abs(math.degrees(t0) - 23.464) < 0.01, math.degrees(t0)      # limit.json
    d = math.radians
    G = ("graded", None)
    jobs = [("G as driven", *G, t0, 0, 0), ("B50 as driven", "binary", 0.5, t0, 0, 0)]
    jobs += [("payload +%d kg" % k, *G, theta_torque(m=M + k), 0, 0) for k in (5, 10, 20)]
    jobs += [("torque %+d %%" % k, *G, theta_torque(tau=TAU * (1 + k / 100)), 0, 0) for k in (-20, 20)]
    jobs += [("C_rr 0.02", *G, theta_torque(crr=0.02), 0, 0)]
    jobs += [("mu eta %.1f" % k, *G, theta_traction(k), 0, 0) for k in (0.3, 0.4, 0.5)]
    jobs += [("both ramps %+g deg" % k, *G, t0, d(k), d(k)) for k in (-2, -1, 1, 2, 3)]
    jobs += [("adverse %g deg" % k, *G, t0, d(k), d(-k)) for k in (0.5, 1, 1.5, 2, 2.5, 3)]
    jobs += [("1:12 only %+g deg" % k, *G, t0, d(k), 0) for k in (1, 2, 3, 4)]
    with Pool(max(1, min(8, (os.cpu_count() or 4) - 2))) as pool:
        real = pool.map_async(real_case, [j + (survey, rdir) for j in jobs], chunksize=1)
        scenes = dict(pool.map(scene_case, list(g.SCENES), chunksize=1))
        real = real.get()
    for r in real[:2]:
        with open(os.path.join(out, "starts_%s.csv" % r["case"].split()[0]), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(("x", "y", "margin_m"))
            w.writerows(r["field"])
    for r in real:
        del r["field"]
    with open(os.path.join(out, "sensitivity.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(real[0]))
        w.writeheader()
        w.writerows(real)
    print("  ".join(real[0]))
    for r in real:
        print("  ".join(str(v) for v in r.values()))
    names = [c[0] for c in SCENE_COSTS]
    with open(os.path.join(out, "scenes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scene"] + names)
        for sid, row in scenes.items():
            w.writerow([sid] + [row[n] for n in names])
            print("%-9s" % sid, "  ".join("%s=%s" % (n, row[n]) for n in names))
    for n in names:
        print("%-7s routes equal to G in %d, to B50 in %d of %d" % (
            n, sum(r[n] == r["G"] for r in scenes.values()), sum(r[n] == r["B50"] for r in scenes.values()), len(scenes)))
    print("--- Nav2's plans:")
    with open(planner_csv, encoding="utf-8") as f:
        print(f.read()[:7000])


if __name__ == "__main__":
    main()
