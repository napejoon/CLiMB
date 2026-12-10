#!/usr/bin/env python3
"""Other slope costs on the floor of the real S1 drives, planned the way the robot's NavFn plans.

Which ramp each cost sends the robot over, and how strongly it prefers that ramp, on the
surveyed elevation that the robot's own G and B50 grids were made from. Nothing here runs on
the robot or needs ROS; the drive bags are only read for the poses the robot passed through.

  python3 real_costmap.py survey p1.npz --ramps ramps_20261207.json --out p1_survey.npz
  python3 compare_costs.py p1_survey.npz --base floor0_map.yaml --limit limit.json \\
      --ramps ramps_20261207.json --plans plans.txt --ref survey_20261207 --out DIR [--bags BAG ...]
  python3 compare_costs.py selftest

Costs. All share the vetoes of geometry.occupancy (step, roughness, slope over theta_max)
and the robot's theta_max and C_rr from --limit; they differ only in how a slope is priced:
  G    this work: the extra climbing force over a 1:12 ramp, 0 up to 1:12
  B50  the weighted sum of Zheng et al., thresholded at 0.5 (the baseline of the drives)
  B30  the same sum thresholded at 0.3
  L    the slope angle over theta_max, from 0: G's slope layer, priced linearly from flat
  Lf   linear in the angle from 1:12 (0) to theta_max (1): G's zero point without the force
  W    the same weighted sum used as a cost, not thresholded (a continuous cost, the way
       Wermelinger et al. use theirs; the weights are Zheng's 0.3 / 0.5 / 0.2 of geometry.Params)
The grids are written by real_costmap.cmd_cost itself, the code that wrote the robot's: its
condition list is swapped for these six and geometry.occupancy learns modes L, Lf and W. With
--ref, cost_G and cost_B50 must come out byte for byte the grids the robot loaded.

Planning. The robot's global costmap (its Nav2 parameters): static layer with
trinary_costmap false, inflation 0.40 m at scale 2.5 around a footprint whose inscribed radius
is 0.15 m, 0.1 m cells. NavFn's cell cost 50 + 0.8 c, unknown cells 253 (allow_unknown), and
NavFn's potential (use_astar false): spread from the goal, each cell from its two lower
4-neighbours with NavFn::updateCell's interpolation, cells taken in order of potential where
NavFn takes them in bands of it. The plan from a start descends that potential. The ramp
choices are checked against NavFn's own 32 plans in plans.txt. --planner dijkstra searches the
8-connected grid of geometry.plan instead: its distances run up to 8 % long off the axes and
diagonals, enough to swap the ramps on this floor (see the report).
The search runs inside --crop (the costmap is built on the whole grid first); the crop must
not change a choice, which a run with a wider --crop checks.

Margin. The cost to the goal over the other ramp minus over the chosen one, in metres of free
floor (a free 0.1 m cell costs 50 to enter): the detour on flat floor that the plan would
accept to keep its ramp. Signed in the tables: positive means the 1:12 ramp is cheaper.
"""
import argparse
import csv
import json
import math
import os
import re
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_costmap as rc  # noqa: E402
import real_plan_check as rpc  # noqa: E402  static_cost: StaticLayer with trinary_costmap false
import real_s1_fig as fig  # noqa: E402  footprint, crossed: the ramps as the paper's figure reads them

g = rc.g
RES = 2 * rc.RES                     # 0.1 m, the robot's map and costmap
INSCRIBED = 0.15                     # m, footprint x -0.15..0.39, y -0.25..0.25: nearest edge to base_link
INFLATION_R, SCALE = 0.40, 2.5       # global costmap inflation_layer
NEUTRAL, FACTOR = 50, 0.8            # NavFn COST_NEUTRAL, COST_FACTOR
FREE_M = NEUTRAL / RES               # cost of 1 m of free floor, straight
STEPS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
         (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]   # geometry.plan's
GOAL = (8.0, 0.36)                   # the goal of every real drive
TAPE = (-2.376, 0.863)               # the taped start of every real drive
APPROACH_X = 4.0                     # m: a drive's poses up to here are its approach (the 1:12 stage pose is at x 4.0)
VARIANTS = (("G", "graded", None), ("B50", "binary", 0.5), ("B30", "binary", 0.3),
            ("L", "linear", None), ("Lf", "linear_free", None), ("W", "weighted", None))
GENTLE, STEEP = "1:12", "12 deg"     # ramp names in the ramps JSON


# --- the two extra costs, in geometry.occupancy's terms -------------------------------------
def _veto(slope, step, rough, p):
    return (step >= p.step_max) | (slope >= p.slope_max) | (rough >= p.rough_max)


def _scaled(c):
    """0 stays free, (0, 1] becomes 1..99, as graded_occ maps its cost."""
    return np.where(c <= 0.0, 0.0, 1.0 + np.round(98.0 * np.clip(c, 0.0, 1.0)))


def linear_occ(slope, step, rough, grade, p):
    return np.where(_veto(slope, step, rough, p), 100.0, _scaled(grade / p.slope_max))


def linear_free_occ(slope, step, rough, grade, p):
    """Lf: G's zero point, but linear in the angle instead of the force (review item, 10 Dec 2026)."""
    c = (grade - p.slope_free) / (p.slope_max - p.slope_free)
    return np.where(_veto(slope, step, rough, p), 100.0, _scaled(c))


def weighted_occ(slope, step, rough, grade, p):
    tc = p.k_h * step / p.step_max + p.k_s * slope / p.slope_max + p.k_r * rough / p.rough_max
    return np.where(_veto(slope, step, rough, p), 100.0, _scaled(tc))


def make_grids(a):
    """cost_<name>.pgm/.yaml of every variant in a.out, by real_costmap.cmd_cost."""
    import types
    own, extra = g.occupancy, {"linear": linear_occ, "linear_free": linear_free_occ, "weighted": weighted_occ}

    def occupancy(mode, slope, step, rough, grade, p):
        return extra[mode](slope, step, rough, grade, p) if mode in extra else own(mode, slope, step, rough, grade, p)

    conditions = rc.CONDITIONS
    g.occupancy, rc.CONDITIONS = occupancy, VARIANTS
    try:
        rc.cmd_cost(types.SimpleNamespace(elev=[a.survey], base=a.base, limit=a.limit, out=a.out,
                                          patch_only=False, png=None, view=None))
    finally:
        g.occupancy, rc.CONDITIONS = own, conditions
    return {name: rc.read_base(os.path.join(a.out, "cost_%s.yaml" % name)) for name, _, _ in VARIANTS}


# --- the robot's costmap and NavFn's cell cost ----------------------------------------------
def costmap(occ):
    """Global costmap of a grid: StaticLayer (trinary_costmap false), then InflationLayer."""
    st = rpc.static_cost(occ).astype(np.int64)
    lethal = st == 254
    d = distance_transform_edt(~lethal) * RES
    infl = np.where(d <= INSCRIBED + 1e-9, 253, np.floor(252 * np.exp(-SCALE * (d - INSCRIBED)))).astype(np.int64)
    infl[lethal] = 254
    near = d <= INFLATION_R + 1e-9
    out = st.copy()
    # an unknown cell takes an inflated cost only from the inscribed radius in (inflate_unknown false)
    out[near] = np.where(st[near] == 255, np.where(infl[near] >= 253, infl[near], 255),
                         np.maximum(st[near], infl[near]))
    return out


def navfn_step(cm):
    """NavFn's cost of entering a cell, nan where it may not (NavFn::setCostmap, allow_unknown)."""
    v = np.floor(NEUTRAL + FACTOR * cm.astype(float))
    v = np.where(cm == 255, 253.0, v)
    return np.where((cm >= 253) & (cm != 255), np.nan, v)


# --- search ---------------------------------------------------------------------------------
def graph(step):
    """8-connected moves; a -> b costs k * step[b]. No move into or out of a nan cell."""
    h, w = step.shape
    idx = np.arange(h * w).reshape(h, w)
    ok = np.isfinite(step)
    src, dst, val = [], [], []
    for dr, dc, k in STEPS:
        r0, r1, c0, c1 = max(0, -dr), h - max(0, dr), max(0, -dc), w - max(0, dc)
        a, b = idx[r0:r1, c0:c1].ravel(), idx[r0 + dr:r1 + dr, c0 + dc:c1 + dc].ravel()
        m = ok.flat[a] & ok.flat[b]
        src.append(a[m])
        dst.append(b[m])
        val.append(k * step.flat[b[m]])
    return csr_matrix((np.concatenate(val), (np.concatenate(src), np.concatenate(dst))), shape=(h * w, h * w))


def cost_to(step, goal_rc):
    """(J, nxt): for every cell the cost of its cheapest path to the goal and the next cell on it
    (-9999 where there is none). One search over the reversed moves."""
    h, w = step.shape
    J, nxt = dijkstra(graph(step).T.tocsr(), indices=goal_rc[0] * w + goal_rc[1], return_predecessors=True)
    return J.reshape(h, w), nxt


def path_from(nxt, start_rc, shape):
    i, out = start_rc[0] * shape[1] + start_rc[1], []
    while i >= 0:
        out.append(divmod(int(i), shape[1]))
        i = nxt[i]
    return out


def navfn_potential(step, goal_rc):
    """NavFn's potential from the goal over cell costs step (nan: obstacle)."""
    import heapq
    h, w = step.shape
    cost = np.where(np.isfinite(step), step, -1.0).ravel().tolist()
    INF = 1e10
    pot = [INF] * (h * w)
    i0 = goal_rc[0] * w + goal_rc[1]
    pot[i0] = 0.0
    heap = [(0.0, i0)]
    while heap:
        p, i = heapq.heappop(heap)
        if p > pot[i]:
            continue
        r, c = divmod(i, w)
        for n, inside in ((i - w, r > 0), (i + w, r < h - 1), (i - 1, c > 0), (i + 1, c < w - 1)):
            if not inside or cost[n] < 0:
                continue
            hf = cost[n]
            nr, nc = divmod(n, w)
            ta = min(pot[n - w] if nr > 0 else INF, pot[n + w] if nr < h - 1 else INF)
            tc = min(pot[n - 1] if nc > 0 else INF, pot[n + 1] if nc < w - 1 else INF)
            if tc < ta:
                ta, tc = tc, ta
            dc = tc - ta
            if dc >= hf:
                new = ta + hf
            else:
                d = dc / hf
                new = ta + hf * (-0.2301 * d * d + 0.5307 * d + 0.7040)
            if new < pot[n]:
                pot[n] = new
                heapq.heappush(heap, (new, n))
    out = np.array(pot).reshape(h, w)
    out[out >= INF] = np.inf
    return out


def descend(pot, start_rc):
    """Cells from start down the potential to its minimum, one of the 8 neighbours at a time."""
    h, w = pot.shape
    out = [tuple(start_rc)]
    while True:
        r, c = out[-1]
        nb = [(pot[r + dr, c + dc], (r + dr, c + dc)) for dr, dc, _ in STEPS
              if 0 <= r + dr < h and 0 <= c + dc < w]
        best = min(nb)
        if best[0] >= pot[r, c]:
            return out
        out.append(best[1])


def solve(step, goal_rc, planner):
    """(J, path): cost to the goal of every cell, and start -> cells of the plan."""
    if planner == "navfn":
        J = navfn_potential(step, goal_rc)
        return J, lambda s: descend(J, s)
    J, nxt = cost_to(step, goal_rc)
    return J, lambda s: path_from(nxt, s, step.shape)


def selftest():
    """cost_to's reversed search gives geometry.plan's forward cost from every start tried, and
    on a free floor 4 to 8 m from the goal NavFn's potential is the straight-line distance
    within 3 %, where the 8-connected search is up to 8 % long (closer to the goal NavFn's
    error is larger: 7 % at 1 to 2 m, as the first-order update it uses has)."""
    h = 161
    step = np.full((h, h), float(NEUTRAL))
    pot = navfn_potential(step, (80, 80))
    J8 = cost_to(step, (80, 80))[0]
    R, C = np.mgrid[:h, :h]
    dist = np.hypot(R - 80, C - 80) * NEUTRAL
    far = (dist >= 40 * NEUTRAL) & (dist < 80 * NEUTRAL)
    e_nav, e_8 = np.abs(pot[far] / dist[far] - 1).max(), (J8[far] / dist[far] - 1).max()
    assert e_nav < 0.03 and e_8 > 0.08, (e_nav, e_8)
    print("selftest: free floor 4 to 8 m from the goal, longest error from the straight line: "
          "NavFn potential %.1f %%, 8-connected search %.1f %%" % (100 * e_nav, 100 * e_8))
    rng = np.random.default_rng(1)
    cost = rng.integers(0, 253, (30, 40))
    cost[5:25, 18:21] = 254
    cost[14:16, 18:21] = 120                       # a gap in the wall
    step = np.where(cost >= 254, np.nan, cost * g.COST_FACTOR + g.NEUTRAL_COST)
    goal = (3, 37)
    J, nxt = cost_to(step, goal)
    for start in ((27, 2), (0, 0), (15, 10), (29, 39)):
        path, total = g.plan(cost.astype(np.int32), start, goal)
        assert abs(J[start] - total) < 1e-6, (start, J[start], total)
        mine = path_from(nxt, start, cost.shape)
        assert mine[0] == start and mine[-1] == goal
        walked = sum(k * step[b] for a_, b in zip(mine, mine[1:])
                     for k in [1.0 if abs(a_[0] - b[0]) + abs(a_[1] - b[1]) == 1 else 1.414])
        assert abs(walked - total) < 1e-6, (walked, total)
    print("selftest ok: reversed search = geometry.plan on 4 starts")


# --- the floor ------------------------------------------------------------------------------
def cell_xy(shape, origin):
    return np.meshgrid(origin[0] + (np.arange(shape[1]) + 0.5) * RES, origin[1] + (np.arange(shape[0]) + 0.5) * RES)


def to_rc(x, y, origin):
    return int((y - origin[1]) / RES), int((x - origin[0]) / RES)


def ramp_mask(r, X, Y, pad=RES / 2):
    a, u, n, w, run = fig.footprint(r)
    along, up = (X - a[0]) * u[0] + (Y - a[1]) * u[1], (X - a[0]) * n[0] + (Y - a[1]) * n[1]
    return (along >= -pad) & (along <= w + pad) & (up >= -pad) & (up <= run + pad)


def ramp_price(nav, r, origin):
    """What crossing a ramp up its centre line adds over free floor, in metres of free floor:
    the sum of (cell cost - 50) / 50 times 0.1 m, from 0.3 m before its foot to 0.3 m past its top."""
    a, u, n, w, run = fig.footprint(r)
    c = a + u * w / 2
    tot = 0.0
    for t in np.arange(-0.3, run + 0.3 + 1e-9, RES):
        rr, cc = to_rc(*(c + n * t), origin)
        tot += (nav[rr, cc] - NEUTRAL) / NEUTRAL * RES
    return tot


def read_pairs(path):
    """plans.txt of real_plan_check: {n: (sx, sy, gx, gy, {cond: ramp})}."""
    num = r"\(\s*([-\d.]+),\s*([-\d.]+)\)"
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"(\w+)\s+(\d+)\s+%s\s+%s\s+([\d.]+)\s+(1:12|12 deg)" % (num, num), line)
            if m:
                k = int(m.group(2))
                sx, sy, gx, gy = (float(v) for v in m.group(3, 4, 5, 6))
                out.setdefault(k, (sx, sy, gx, gy, {}))[4][m.group(1)] = m.group(8)
    return out


def drive_approach(bag):
    """The robot's pose (rc.POSE_TOPIC) during one drive, (x, y), from the first pose until x reaches APPROACH_X."""
    pts = sorted((t, m.pose.pose.position.x, m.pose.pose.position.y)
                 for _, _, m, t in rc.bag_messages(bag, [rc.POSE_TOPIC]))
    xy = np.array([p[1:] for p in pts])
    past = np.nonzero(xy[:, 0] >= APPROACH_X)[0]
    return xy[:past[0]] if len(past) else xy


# --- main -----------------------------------------------------------------------------------
def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("survey", help="elevation patch from real_costmap.py survey")
    ap.add_argument("--base", required=True)
    ap.add_argument("--limit", required=True)
    ap.add_argument("--ramps", required=True)
    ap.add_argument("--plans", required=True, help="plans.txt: start-goal pairs and NavFn's ramp choices")
    ap.add_argument("--ref", help="folder with the robot's cost_G.pgm and cost_B50.pgm")
    ap.add_argument("--bags", nargs="*", default=[], help="S1 drive bags (the robot's pose on real_costmap.POSE_TOPIC)")
    ap.add_argument("--planner", choices=("navfn", "dijkstra"), default="navfn")
    ap.add_argument("--crop", type=float, nargs=4, default=(-8.0, 13.0, -5.0, 5.0), metavar=("X0", "X1", "Y0", "Y1"),
                    help="m, the box searched (default: 21 x 10 m around the ramps)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    grids = make_grids(a)
    if a.ref:
        for name in ("G", "B50"):
            with open(os.path.join(a.out, "cost_%s.pgm" % name), "rb") as f1, \
                    open(os.path.join(a.ref, "cost_%s.pgm" % name), "rb") as f2:
                same = f1.read() == f2.read()
            say("cost_%s.pgm %s the robot's grid in %s" % (name, "is byte for byte" if same else "DIFFERS FROM",
                                                              os.path.basename(os.path.normpath(a.ref))))
    with open(a.ramps, encoding="utf-8") as f:
        ramps = {r["name"]: r for r in json.load(f)["ramps"]}
    p = g.Params.from_fit(a.limit)
    say("theta_max %.2f deg, C_rr %.3f; goal of the drives (%.2f, %.2f); planner %s, search box x %g..%g y %g..%g"
        % (math.degrees(p.slope_max), p.c_rr, *GOAL, a.planner, *a.crop))

    pairs = read_pairs(a.plans)
    drives = {os.path.basename(os.path.normpath(b)): drive_approach(b) for b in a.bags}
    goals = sorted({(v[2], v[3]) for v in pairs.values()} | {GOAL})
    rows, fields, prices = [], {}, {}
    for name, _, _ in VARIANTS:
        occ, origin = grids[name]
        r0, c0 = to_rc(a.crop[0], a.crop[2], origin)
        r1, c1 = to_rc(a.crop[1], a.crop[3], origin)
        box = (slice(max(r0, 0), r1), slice(max(c0, 0), c1))
        nav = navfn_step(costmap(occ))[box]                     # inflation sees the whole grid
        bare = navfn_step(rpc.static_cost(occ).astype(np.int64))[box]
        origin = (origin[0] + box[1].start * RES, origin[1] + box[0].start * RES)
        X, Y = cell_xy(nav.shape, origin)
        block = {k: ramp_mask(r, X, Y) for k, r in ramps.items()}
        prices[name] = {k: ramp_price(bare, r, origin) for k, r in ramps.items()}
        for goal in goals:
            grc = to_rc(*goal, origin)
            J, plan = solve(nav, grc, a.planner)
            Jv = {k: solve(np.where(block[other], np.nan, nav), grc, a.planner)[0]
                  for k, other in ((GENTLE, STEEP), (STEEP, GENTLE))}
            margin = (Jv[STEEP] - Jv[GENTLE]) / FREE_M          # m of free floor, + = 1:12 cheaper
            if goal == GOAL:
                fields[name] = (margin, origin, nav.shape)
            for k, (sx, sy, gx, gy, ref) in sorted(pairs.items()):
                if (gx, gy) != goal:
                    continue
                src = to_rc(sx, sy, origin)
                over = fig.crossed(np.array([(X[c], Y[c]) for c in plan(src)]), list(ramps.values()))
                rows.append(dict(cost=name, pair=k, start="%.2f %.2f" % (sx, sy), goal="%.2f %.2f" % (gx, gy),
                                 ramp=" and ".join(over) or "none", margin_m=round(float(margin[src]), 2),
                                 navfn=ref.get(name, "")))

    say()
    say("Price of crossing each ramp up its centre line, in metres of free floor (rise 69 mm on both);")
    say("the grid's own cost, without inflation; nan: a lethal cell on the line.")
    say("%-4s %8s %8s" % ("cost", GENTLE, STEEP))
    for name, _, _ in VARIANTS:
        say("%-4s %8.2f %8.2f" % (name, prices[name][GENTLE], prices[name][STEEP]))

    say()
    say("16 start-goal pairs of plans.txt: the ramp the plan crosses (both: along the seam), the margin")
    say("at the start (m of free floor, + = 1:12 cheaper), and agreement with NavFn's own plans.txt.")
    say("%-4s %5s %6s %5s %13s  %s" % ("cost", "1:12", "12 deg", "both", "margin", "agrees with NavFn"))
    for name, _, _ in VARIANTS:
        rs = [r for r in rows if r["cost"] == name]
        known = [r for r in rs if r["navfn"]]
        miss = [str(r["pair"]) for r in known if r["ramp"] != r["navfn"]]
        say("%-4s %5d %6d %5d %13s  %s" % (
            name, sum(r["ramp"] == GENTLE for r in rs), sum(r["ramp"] == STEEP for r in rs),
            sum(" and " in r["ramp"] for r in rs),
            "%+.2f..%+.2f" % (min(r["margin_m"] for r in rs), max(r["margin_m"] for r in rs)),
            ("%d of %d" % (len(known) - len(miss), len(known)) + (" (not pair %s)" % ", ".join(miss) if miss else ""))
            if known else "-"))
    with open(os.path.join(a.out, "pairs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    say()
    say("Margin at the taped start of the drives (%.3f, %.3f), m of free floor, + = 1:12 cheaper:" % TAPE)
    say("  ".join("%s %+.2f" % (name, fields[name][0][to_rc(*TAPE, fields[name][1])]) for name, _, _ in VARIANTS))
    if drives:
        say()
        say("Approach of the real drives (poses up to x = %.1f m): from how many poses each cost would" % APPROACH_X)
        say("plan over the 1:12 ramp, how often that changes from one pose to the next, and the smallest")
        say("margin met (m of free floor).")
        say("%-4s %-6s %16s %6s %12s" % ("cost", "drives", "1:12 / poses", "swaps", "min |margin|"))
        for name, _, _ in VARIANTS:
            margin, origin, shape = fields[name]
            for cond in ("G", "B50"):
                n, gentle, swaps, low, k = 0, 0, 0, np.inf, 0
                for bag, xy in drives.items():
                    if "_%s_" % cond not in bag:
                        continue
                    k += 1
                    m = np.array([margin[to_rc(x, y, origin)] for x, y in xy])
                    m = m[~np.isnan(m) & (m != 0)]          # +inf: no way over the 12 deg ramp
                    s = np.sign(m)
                    n, gentle, swaps = n + len(s), gentle + int((s > 0).sum()), swaps + int((s[1:] != s[:-1]).sum())
                    low = min(low, float(np.abs(m).min())) if len(m) else low
                say("%-4s %-6s %16s %6d %12.2f" % (name, "%d %s" % (k, cond), "%d / %d" % (gentle, n), swaps, low))

    with open(os.path.join(a.out, "compare.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    figure(fields, ramps, drives, os.path.join(a.out, "compare.png"))


def figure(fields, ramps, drives, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_, axes = plt.subplots(len(fields), 1, figsize=(9, 2.3 * len(fields)), sharex=True)
    for ax, (name, (margin, origin, shape)) in zip(axes, fields.items()):
        ext = [origin[0], origin[0] + shape[1] * RES, origin[1], origin[1] + shape[0] * RES]
        # nan: no way to the goal (walls, inflation); exactly 0: the upper floor, where neither
        # ramp is on the way; +inf: no way over the 12 deg ramp (B30), drawn as the darkest blue
        show = np.ma.masked_where(np.isnan(margin) | (margin == 0), np.clip(margin, -1, 1))
        im = ax.imshow(show, origin="lower", extent=ext, cmap="RdBu", vmin=-1, vmax=1, interpolation="nearest")
        if show.min() < 0 < show.max():
            ax.contour(*cell_xy(shape, origin), show, levels=[0], colors="k", linewidths=0.8)
        for r in ramps.values():
            a, u, n, w, run = fig.footprint(r)
            q = np.array([a, a + u * w, a + u * w + n * run, a + n * run, a])
            ax.plot(q[:, 0], q[:, 1], "k-", lw=1)
        for xy in drives.values():
            ax.plot(xy[:, 0], xy[:, 1], "-", color="0.3", lw=0.6)
        ax.plot(*GOAL, "k*", ms=8)
        ax.set_xlim(-3.0, 8.6)
        ax.set_ylim(-1.9, 2.0)
        ax.set_aspect("equal")
        ax.set_ylabel("%s\ny (m)" % name)
        fig_.colorbar(im, ax=ax, fraction=0.025, label="margin (m)")
    axes[-1].set_xlabel("map x (m). Colour: margin at each start, blue = the plan takes the 1:12 ramp, red = the 12 deg one;\n"
                        "black line: where the two cost the same; grey lines: the 10 real drives; star: their goal")
    fig_.tight_layout()
    fig_.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
