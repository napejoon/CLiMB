#!/usr/bin/env python3
"""NavFn as Nav2 runs it (use_astar false), ported from nav2_navfn_planner/src/navfn.cpp (jazzy),
to find why the plans of the 8 Dec 2026 attempt switched ramps (Sec. VI of the paper).

compare_costs.py takes cells in order of potential and so finds the cheaper route. NavFn does not:
  - it spreads out from the ROBOT, in bands of potential 100, and stops when the goal cell has a value;
  - it looks at a neighbour again only if the gain is over 0.707 of that cell's cost (KEEP). The small
    gains it skips add up along a route to about 0.2 m of free floor on these ramps;
  - its worldToMap ROUNDS to a cell index and mapToWorld gives the cell's corner. compare_costs.to_rc floors.
Results (27 Dec 2026) in thesis/experiments/real_ramps/review_20261227/. No new drive.

  python3 real_costmap.py survey p1.npz --ramps ramps_20261207.json --out P1_SURVEY.npz
  python3 navfn_exact.py P1_SURVEY.npz REAL_RAMPS_DIR OUT_DIR [DRIVE_BAG ...]
"""
import contextlib
import csv
import io
import json
import math
import os
import sys
import tempfile
import time
import types
from array import array
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_costs as cc  # noqa: E402
import review_sensitivity as rs  # noqa: E402

HIGH, OBS = 1.0e10, 254
KEEP = 0.707106781            # INVSQRT2 in updateCell: the part of a cell's cost a gain must exceed


def cost_array(cm):
    """NavFn::setCostmap (ROS, allow_unknown) and the border of setupNavFn."""
    c = np.where(cm < 253, np.minimum(np.floor(50 + 0.8 * cm), 253), np.where(cm == 255, 253, OBS)).astype(int)
    c[0, :] = c[-1, :] = c[:, 0] = c[:, -1] = OBS
    return c


def propagate(c, robot, goal, stop=True, keep=KEEP):
    """propNavFnDijkstra: potential from the robot's cell; (row, col) cells."""
    ny, nx = c.shape
    cost, ns = c.ravel().tolist(), nx * ny
    pot = array("f", [HIGH]) * ns
    pend = bytearray(ns)
    k, g = robot[0] * nx + robot[1], goal[0] * nx + goal[1]
    pot[k] = 0.0
    cur, nxt, over, T = [], [], [], float(OBS)

    def push(buf, n):
        if 0 <= n < ns and not pend[n] and cost[n] < OBS and len(buf) < 10000:
            buf.append(n)
            pend[n] = 1
    for n in (k + 1, k - 1, k - nx, k + nx):
        push(cur, n)
    for _ in range(max(ns // 20, nx + ny)):
        if not cur and not nxt:
            break
        for n in cur:
            pend[n] = 0
        for n in cur:
            if cost[n] >= OBS:
                continue
            le, ri, u, d = pot[n - 1], pot[n + 1], pot[n - nx], pot[n + nx]
            tc, ta, hf = min(le, ri), min(u, d), cost[n]
            dc = tc - ta
            if dc < 0:
                dc, ta = -dc, tc
            if dc >= hf:
                p = ta + hf
            else:
                q = dc / hf
                p = ta + hf * (-0.2301 * q * q + 0.5307 * q + 0.7040)
            if p < pot[n]:
                pot[n] = p
                buf = nxt if p < T else over
                for v, m in ((le, n - 1), (ri, n + 1), (u, n - nx), (d, n + nx)):
                    if v > p + keep * cost[m]:
                        push(buf, m)
        cur, nxt = nxt, []
        if not cur:
            T += 100.0
            cur, over = over, []
        if stop and pot[g] < HIGH:
            break
    return pot


def path(pot, shape, goal, robot):
    """NavFn::calcPath from the goal's cell back to the robot's: (row, col) floats."""
    ny, nx = shape
    ns, grad, out, dx, dy = nx * ny, {}, [], 0.0, 0.0
    st = goal[0] * nx + goal[1]

    def g(n):
        if n in grad:
            return grad[n]
        cv, x, y = pot[n], 0.0, 0.0
        if nx <= n <= ns - nx:
            if cv >= HIGH:
                x = -OBS if pot[n - 1] < HIGH else OBS if pot[n + 1] < HIGH else 0.0
                y = -OBS if pot[n - nx] < HIGH else OBS if pot[n + nx] < HIGH else 0.0
            else:
                x = (pot[n - 1] - cv if pot[n - 1] < HIGH else 0) + (cv - pot[n + 1] if pot[n + 1] < HIGH else 0)
                y = (pot[n - nx] - cv if pot[n - nx] < HIGH else 0) + (cv - pot[n + nx] if pot[n + nx] < HIGH else 0)
        h = math.hypot(x, y)
        grad[n] = (x / h, y / h) if h > 0 else (0.0, 0.0)
        return grad[n]
    rnd = lambda v: int(math.copysign(math.floor(abs(v) + 0.5), v))  # noqa: E731  C round()
    for _ in range(4 * max(nx, ny)):
        near = max(0, min(ns - 1, st + rnd(dx) + nx * rnd(dy)))
        if pot[near] < 50:
            return out + [tuple(robot)]
        out.append((st // nx + dy, st % nx + dx))
        box = [st + a + b for a in (-nx, 0, nx) for b in (-1, 0, 1)]
        if any(pot[n] >= HIGH for n in box) or (len(out) > 2 and out[-1] == out[-3]):
            m, low = st, int(pot[st])
            for n in box:
                if pot[n] < low:
                    m, low = n, int(pot[n])
            st, dx, dy = m, 0.0, 0.0
            if pot[st] >= HIGH:
                return []
            continue
        a, b, e, f = g(st), g(st + 1), g(st + nx), g(st + nx + 1)
        x, y = ((1 - dy) * ((1 - dx) * a[i] + dx * b[i]) + dy * ((1 - dx) * e[i] + dx * f[i]) for i in (0, 1))
        if x == 0 and y == 0:
            return []
        h = 0.5 / math.hypot(x, y)
        dx, dy = dx + x * h, dy + y * h
        if dx > 1:
            st, dx = st + 1, dx - 1
        if dx < -1:
            st, dx = st - 1, dx + 1
        if dy > 1:
            st, dy = st + nx, dy - 1
        if dy < -1:
            st, dy = st - nx, dy + 1
    return []


D = math.radians
T0 = rs.theta_torque()
CASES = {                      # Table III of the camera-ready paper: mode, threshold, theta_max, slope error on 1:12, on 12 deg
    "G as driven": ("graded", None, T0, 0, 0), "B50 as driven": ("binary", .5, T0, 0, 0),
    "payload +10 kg": ("graded", None, rs.theta_torque(m=rs.M + 10), 0, 0),
    "payload +20 kg": ("graded", None, rs.theta_torque(m=rs.M + 20), 0, 0),
    "torque +20 %": ("graded", None, rs.theta_torque(tau=rs.TAU * 1.2), 0, 0),
    "mu eta 0.4": ("graded", None, rs.theta_traction(.4), 0, 0), "mu eta 0.3": ("graded", None, rs.theta_traction(.3), 0, 0),
    "both ramps +2 deg": ("graded", None, T0, D(2), D(2)), "both ramps -2 deg": ("graded", None, T0, D(-2), D(-2)),
    "adverse 1 deg": ("graded", None, T0, D(1), D(-1)), "adverse 1.5 deg": ("graded", None, T0, D(1.5), D(-1.5))}
SURVEY = ROOT = RAMPS = None
GRIDS = {}


def setup(survey, root):
    global SURVEY, ROOT, RAMPS
    SURVEY, ROOT = survey, root
    with open(os.path.join(root, "ramps_20261207.json"), encoding="utf-8") as f:
        RAMPS = {r["name"]: r for r in json.load(f)["ramps"]}


def grid(case):
    """(NavFn cost array, origin) of a case, cut to rs.CROP; made by the code that wrote the robot's grids."""
    if case not in GRIDS:
        mode, thr, tmax, dg, ds = CASES[case]
        own, conds = rs.g.occupancy, cc.rc.CONDITIONS

        def err(s):
            return np.where(s < rs.FLOOR, s, np.maximum(s + np.where(s < rs.SPLIT, dg, ds), 0.0))

        def occupancy(m, slope, step, rough, grade, p):
            p.slope_max = tmax
            return own(m, err(slope), step, rough, err(grade), p)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            rs.g.occupancy, cc.rc.CONDITIONS = occupancy, (("X", mode, thr),)
            try:
                cc.rc.cmd_cost(types.SimpleNamespace(
                    elev=[SURVEY], base=os.path.join(ROOT, "survey_20261207", "floor0_map.yaml"),
                    limit=os.path.join(ROOT, "limit.json"), out=tmp, patch_only=False, png=None, view=None))
            finally:
                rs.g.occupancy, cc.rc.CONDITIONS = own, conds
            occ, o = cc.rc.read_base(os.path.join(tmp, "cost_X.yaml"))
        r0, c0 = (max(v, 0) for v in cc.to_rc(rs.CROP[0], rs.CROP[2], o))
        r1, c1 = cc.to_rc(rs.CROP[1], rs.CROP[3], o)
        GRIDS[case] = cost_array(cc.costmap(occ)[r0:r1, c0:c1]), (o[0] + c0 * cc.RES, o[1] + r0 * cc.RES)
    return GRIDS[case]


def cell(p, o):
    """NavfnPlanner::worldToMap: round, not floor."""
    return tuple(int(math.floor((p[i] - o[i]) / cc.RES + 0.5)) for i in (1, 0))


def solve(job):
    """(case, start, goal, stop, keep, closed ramp or None) -> job, (ramp crossed, cost in m of free floor)"""
    case, start, goal, stop, keep, closed = job
    c, o = grid(case)
    c, r, q = c.copy(), cell(start, o), cell(goal, o)
    if closed:
        c[cc.ramp_mask(RAMPS[closed], *cc.cell_xy(c.shape, o))] = OBS
    c[r] = 50                                         # clearRobotCell
    pot = propagate(c, r, q, stop, keep)
    pts = path(pot, c.shape, q, r)
    xy = np.array([(o[0] + b * cc.RES, o[1] + a * cc.RES) for a, b in pts])
    ramp = (" and ".join(cc.fig.crossed(xy, list(RAMPS.values()))) or "none") if len(xy) else "no path"
    return job, (ramp, pot[q[0] * c.shape[1] + q[1]] / cc.FREE_M)


def changes(v):
    return sum(a != b for a, b in zip(v, v[1:]))


def main():
    t0 = time.time()
    survey, root, out, bags = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    os.makedirs(out, exist_ok=True)
    setup(survey, root)
    G, B = "G as driven", "B50 as driven"
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)
    pairs = cc.read_pairs(os.path.join(root, "survey_20261207", "plans.txt"))
    known = [("G" if c == "G" else "B50", "pair %d" % k, (G if c == "G" else B, (sx, sy), (gx, gy), True, KEEP, None), w)
             for k, (sx, sy, gx, gy, ref) in sorted(pairs.items()) for c, w in ref.items()]
    for b in sorted(bags):
        got = sorted(((t, np.array([(q.pose.position.x, q.pose.position.y) for q in m.poses]))
                      for _, _, m, t in cc.rc.bag_messages(b, ["/plan"])), key=lambda v: v[0])
        for _, xy in got:
            w = cc.fig.crossed(xy, list(RAMPS.values()))
            if w:                                     # the first plan that crosses a ramp: the drive's choice
                known.append(("drive", os.path.basename(b), (B if "_B50_" in b else G, tuple(xy[0]), tuple(xy[-1]), True, KEEP, None), " and ".join(w)))
                break
    log = []
    with open(os.path.join(root, "review_20261210", "switches.txt"), encoding="utf-8") as f:
        for ln in f:
            w = ln.replace("12 deg", "12_deg").split()
            if len(w) > 5 and w[3] in ("1:12", "12_deg"):
                log.append(((float(w[1]), float(w[2])), w[3].replace("_", " ")))
    variants = (("NavFn as it is", G, True, KEEP), ("no early stop", G, False, KEEP), ("no skipped gains", G, True, 0.0),
                ("neither", G, False, 0.0), ("B50, NavFn as it is", B, True, KEEP))
    jobs = [k[2] for k in known]
    jobs += [(c, p, cc.GOAL, st, kp, None) for p, _ in log for _, c, st, kp in variants]
    jobs += [(c, p, cc.GOAL, True, KEEP, r) for p in [q for q, _ in log] + [cc.TAPE] for c in (G, B) for r in RAMPS]
    starts = {}
    for case in CASES:
        with open(os.path.join(root, "review_20261225", "starts_%s.csv" % ("B50" if case == B else "G"))) as f:
            starts[case] = [(float(r["x"]), float(r["y"])) for r in csv.DictReader(f)]
        jobs += [(case, p, cc.GOAL, True, KEEP, None) for p in starts[case] + [cc.TAPE]]
    jobs = sorted(set(jobs), key=lambda j: j[0])
    with Pool(max(1, min(8, (os.cpu_count() or 4) - 2)), setup, (survey, root)) as pool:
        R = dict(pool.imap_unordered(solve, jobs, chunksize=40))
    for kind in ("G", "B50", "drive"):
        ks = [k for k in known if k[0] == kind]
        say("check %-5s  same ramp as the robot's own NavFn in %d of %d" % (kind, sum(R[k[2]][0] == k[3] for k in ks), len(ks)))
    say("\nThe 37 plans of the attempt of 8 Dec that switched (static grid, no obstacle marks); . = 1:12, S = 12 deg")
    mark = {"1:12": ".", "12 deg": "S"}
    real = [w for _, w in log]
    say("%-22s %s  %2d changes" % ("robot", "".join(mark[w] for w in real), changes(real)))
    for name, c, st, kp in variants:
        v = [R[c, p, cc.GOAL, st, kp, None][0] for p, _ in log]
        say("%-22s %s  %2d changes, %d of 37 as the robot" % (name, "".join(mark.get(w, "?") for w in v), changes(v), sum(a == b for a, b in zip(v, real))))

    def margin(c, p):                                 # the 12 deg route minus the 1:12 route
        return R[c, p, cc.GOAL, True, KEEP, cc.GENTLE][1] - R[c, p, cc.GOAL, True, KEEP, cc.STEEP][1]
    for c in (G, B):
        m = [margin(c, p) for p, _ in log]
        say("%s: 1:12 route cheaper in NavFn's own costs by %+.3f m at the taped start, %+.3f..%+.3f m over the 37 plans" % (c, margin(c, cc.TAPE), min(m), max(m)))
    m = [margin(G, p) for p, _ in log]
    for th in (0, .02, .05, .08, .09, .10, .15):
        cur, n = 1, 0
        for v in m:
            if v * cur < -th:
                cur, n = -cur, n + 1
        say("keep the ramp unless the other is cheaper by more than %.2f m: %d changes" % (th, n))
    say("\nNavFn's ramp from every start of review_20261225/starts_*.csv")
    with open(os.path.join(out, "navfn_sensitivity.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("case", "starts", "share_1_12", "share_both", "taped_start"))
        for case, pts in starts.items():
            v = [R[case, p, cc.GOAL, True, KEEP, None][0] for p in pts]
            row = (case, len(v), round(100 * v.count("1:12") / len(v), 1), round(100 * sum(" and " in x for x in v) / len(v), 1),
                   R[case, cc.TAPE, cc.GOAL, True, KEEP, None][0])
            w.writerow(row)
            say("%-18s %5d starts  1:12 from %5.1f %%  both %4.1f %%  taped start: %s" % row)
            if case in (G, B):
                with open(os.path.join(out, "navfn_starts_%s.csv" % case.split()[0]), "w", newline="") as h:
                    q = csv.writer(h)
                    q.writerow(("x", "y", "ramp"))
                    q.writerows((*p, x) for p, x in zip(pts, v))
    with open(os.path.join(out, "navfn_exact.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("seconds", round(time.time() - t0))


if __name__ == "__main__":
    main()
