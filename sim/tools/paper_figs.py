#!/usr/bin/env python3
"""English, column-width figures and numbers for the ICAIIC 2027 draft
(thesis/papers/icaiic2027). Same computations as all_figs.py, IEEE sizing.

    python3 sim/tools/paper_figs.py                 -> fig_overview, fig_cost_curve (.pdf/.png)
    python3 sim/tools/paper_figs.py results         -> from docs/data (what Nav2 and Gazebo produced):
        fig_scene  S1 from above with the three plans, and the pitch met in Gazebo
        fig_rq2    detour to the 1:12 entrance against the 12 deg ramp's run
        fig_sweep  G's lane for every inflation radius and scale (narrow-lane result)
    python3 sim/tools/paper_figs.py real DIR        -> from Steve's measured force limit:
        results_real.tex          \\real... macros main.tex reads (abstract, results)
        tab_real.tex              lanes per condition with the measured theta_max

DIR is what real_results.sh fills: limit.json (force_limit.py), planner_default.txt
(the 3 Nov run, theta_max 18 deg) and planner_feas.txt (FEAS rerun).
The tilt-board fit and condition R were dropped on 22 Nov 2026.
"""
import argparse
import csv
import json
import math
import os
import re
import sys
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TOOLS = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(TOOLS)
sys.path.insert(0, os.path.join(SIM, "src", "ramp_sim", "ramp_sim"))
sys.path.insert(0, TOOLS)
import geometry as geo  # noqa: E402

PAPER = os.path.join(os.path.dirname(SIM), "thesis", "papers", "icaiic2027")
DATA = os.path.join(SIM, "src", "ramp_sim", "docs", "data")
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
STY = {"B50": ("#e34948", "-."), "B30": ("#2a78d6", "--"), "G": ("#008300", "-")}
# scenes the comparison table shows: the base pair, the width case, the RQ2 switch
TABLE_SCENES = ["S1", "S2", "S3", "R-w90", "E-D2", "E-D2.5", "E-D3", "E-closed"]
LANE = {"A_gentle": "A", "B_steep": "B", "C_lethal": "C", "F_steep": "F", "R_ramp": "R",
        "door1": "door 1", "door2": "door 2", "between-lanes": "flat"}


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"), dpi=200)
    plt.close(fig)


def cost_curve(out):
    degs = np.arange(0, 25.01, 0.25)
    xs = np.arange(-1, 1, geo.RES)
    Xg, _ = np.meshgrid(xs, xs)
    occ = {c: [] for c in STY}
    for d in degs:
        sl, stp, ro, gr = geo.terrain_layers(np.tan(np.radians(d)) * (Xg + 1.0))
        for c, mode, thr in (("B50", "binary", 0.5), ("B30", "binary", 0.3), ("G", "graded", 0.5)):
            p = geo.Params()
            p.tc_thresh = thr
            occ[c].append(geo.occupancy(mode, sl, stp, ro, gr, p)[len(xs) // 2, len(xs) // 2])
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    for c, (col, ls) in STY.items():
        ax.plot(degs, occ[c], color=col, ls=ls, lw=1.3,
                label={"G": "G (graded, ours)", "B50": r"B50 (binary, $\tau$=0.5)",
                       "B30": r"B30 (binary, $\tau$=0.3)"}[c])
    for v, t in ((math.degrees(math.atan(1 / 12)), "1:12"), (12.0, "12°"), (18.0, r"$\theta_{max}$")):
        ax.axvline(v, color="#bbbbbb", lw=0.5, ls=":")
        ax.text(v, 103, t, ha="center", va="bottom", fontsize=7)
    ax.set_xlim(0, 25)
    ax.set_ylim(-3, 112)
    ax.set_xlabel("slope (deg)")
    ax.set_ylabel("occupancy (100 = lethal)")
    ax.legend(loc="center right", frameon=False, fontsize=6.5)
    fig.tight_layout(pad=0.3)
    save(fig, out, "fig_cost_curve")


def parse_planner(path):
    """{(scene, cond): (lane | None, length | None)} from run_trials.sh output."""
    runs = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"^(\S+)\s+(G|B50|B30|R)\s+(.*)$", line)
        if not m:
            continue
        lane = re.search(r"lane=(\S+)", m[3])
        ln = re.search(r"len=([\d.]+)", m[3])
        runs[m[1], m[2]] = (lane[1] if lane else None, float(ln[1]) if ln else None)
    return runs


def rq2_band(runs):
    """Detour G accepts per metre of 12 deg ramp, as rq2_tradeoff_fig.py does it.
    The detour is the R route minus the F route, each taken from whichever
    condition drove it: with a lower measured theta_max B50 may no longer take F,
    and the trade is still there to measure. None if the switch is not inside
    the scenes (G always F, or always R)."""
    took, refused = [], []
    for sid, sc in geo.SCENES.items():
        if not sid.startswith("E-") or (sid, "G") not in runs or runs[sid, "G"][0] is None:
            continue
        def route(lane, first):
            # RESULTS 4.7 takes R from B30 and F from B50; fall back to any
            # condition that drove that way only when they did not
            order = [first] + [c for c in ("B50", "B30", "G", "R") if c != first]
            for c in order:
                got, ln = runs.get((sid, c), (None, None))
                if got == lane:
                    return ln
            return None
        r_len, f_len = route("R_ramp", "B30"), route("F_steep", "B50")
        if r_len is None or f_len is None:
            continue                              # E-closed / E-110: no R-versus-F trade
        ratio = (r_len - f_len) / (sc.h / math.tan(math.radians(12.0)))
        (took if runs[sid, "G"][0] == "R_ramp" else refused).append(ratio)
    if not took or not refused:
        return None
    return max(took), min(refused)


CLAB = {"G": "G (ours)", "B50": "B50", "B30": "B30"}


def deg_txt(d):
    return "1:12" if abs(d - math.degrees(math.atan(1 / 12))) < 0.02 else "%g°" % d


def overview(out):
    """What is learned from the robot offline, and what the planner does with it (figure*)."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.16, 1.3))

    def box(x, y, w, txt, fc="#f2f2f2"):
        ax.add_patch(FancyBboxPatch((x, y), w, 0.6, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=fc, ec="#555555", lw=0.6))
        ax.text(x + w / 2, y + 0.3, txt, ha="center", va="center", fontsize=6.8)

    def arrow(a, b):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#333333",
                                              shrinkA=0, shrinkB=0, mutation_scale=7))
    y1, y0 = 1.25, 0.1
    # 4 Dec 2026: r is the maker's drawing value (MOTOR_TH.md), not a measurement on the robot
    box(0.0, y1, 2.3, "Motor datasheet\nrated torque $\\tau$, wheel radius $r$")
    box(2.55, y1, 2.25, "Measured on the robot\nmass $m$, rolling resistance $C_{rr}$")
    box(5.05, y1, 2.35, "$\\theta_{max}$: steepest slope the motors\nclimb, $F(\\theta_{max}) = 2\\tau / (m g r)$",
        fc="#cde2fb")
    box(7.85, y1, 2.15, "Building code\n$\\theta_{free}$ = 4.76° (1:12)")
    box(0.0, y0, 1.45, "Elevation grid\n0.05 m cells")
    box(1.9, y0, 2.0, "Terrain layers\nslope $\\theta$, step $h$, roughness $r$")
    box(4.35, y0, 3.05, "veto: $h$ ≥ 0.10 m, $r$ ≥ 0.05 m, $\\theta$ ≥ $\\theta_{max}$\n"
        "graded: $c(\\theta)$ from climbing force, Eq. (1)", fc="#d4ecd4")
    box(7.85, y0, 2.15, "Nav2 costmap, unthresholded\nNavFn + Reg. Pure Pursuit")
    for a, b in (((2.3, y1 + 0.3), (2.55, y1 + 0.3)), ((4.8, y1 + 0.3), (5.05, y1 + 0.3)),
                 ((1.45, y0 + 0.3), (1.9, y0 + 0.3)), ((3.9, y0 + 0.3), (4.35, y0 + 0.3)),
                 ((7.4, y0 + 0.3), (7.85, y0 + 0.3)), ((6.2, y1), (6.2, y0 + 0.6)),
                 ((8.4, y1), (7.1, y0 + 0.6))):
        arrow(a, b)
    ax.text(-0.05, y1 + 0.75, "once per robot", fontsize=6.3, color="#555555")
    ax.text(-0.05, y0 + 0.62, "planning", fontsize=6.3, color="#555555", va="bottom")
    ax.set_xlim(-0.05, 10.05)
    ax.set_ylim(0, 2.1)
    ax.axis("off")
    fig.tight_layout(pad=0.1)
    save(fig, out, "fig_overview")


def scene_fig(out, sid="S1"):
    """S1 from above with each condition's Nav2 plan on G's costmap, and the pitch the robot met
    in Gazebo (ground-truth pose)."""
    sc = geo.SCENES[sid]
    z = np.load(os.path.join(DATA, "plans", sid + "_G.costmap.npz"))
    g, (x0, y0), res = z["cost"], z["origin"][:2], float(z["resolution"])
    drives = {(d["scene"], d["cond"]): d for d in csv.DictReader(open(os.path.join(DATA, "drives.csv"),
                                                                       encoding="utf-8"))}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.45, 3.25), gridspec_kw={"height_ratios": [1.45, 1]})
    a1.imshow(g, origin="lower", extent=[x0, x0 + g.shape[1] * res, y0, y0 + g.shape[0] * res],
              cmap="Greys", vmin=0, vmax=330, interpolation="nearest")
    for c in ("B30", "B50", "G"):
        xy = np.loadtxt(os.path.join(DATA, "plans", "%s_%s.path.csv" % (sid, c)), delimiter=",",
                        skiprows=1, ndmin=2)
        if xy.size:
            a1.plot(xy[:, 0], xy[:, 1], color=STY[c][0], ls=STY[c][1], lw=1.3, label=CLAB[c])
    for lane in sc.lanes:
        a1.text(geo.X0 - 0.15, lane.yc, "%s %s" % (lane.name[0], deg_txt(lane.deg)), ha="right",
                va="center", fontsize=6.3)
    a1.plot(*sc.start, "o", ms=3.5, color="#000000")
    a1.plot(*geo.goal_of(sc), "*", ms=6, color="#000000")
    _, _, ex0, ex1, ey0, ey1 = geo.extent(sc)
    ys = [l.yc for l in sc.lanes]
    a1.set_xlim(ex0, ex1)
    a1.set_ylim(max(ey0, min(ys) - 1.6), min(ey1, max(ys) + 1.6))   # the lanes, not the empty field
    a1.set_aspect("equal")
    a1.set_xlabel("x (m)", labelpad=1)
    a1.set_ylabel("y (m)", labelpad=1)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3, frameon=False, fontsize=6.5)
    for c in ("B50", "B30", "G"):
        tr = np.loadtxt(os.path.join(DATA, "drives", "%s_%s.track.csv" % (sid, c)), delimiter=",",
                        skiprows=1, ndmin=2)
        d = drives[sid, c]
        a2.plot(tr[:, 0], -tr[:, 4], color=STY[c][0], ls=STY[c][1], lw=1.1,
                label="%s: %.1f°, %.1f s" % (c, float(d["max_pitch_deg"]), float(d["time_s"])))
    for v, txt in ((math.degrees(math.atan(1 / 12)), "1:12"), (12.0, "12°")):
        a2.axhline(v, color="#bbbbbb", lw=0.5, ls=":")
        a2.text(1.01, v, txt, transform=a2.get_yaxis_transform(), fontsize=6, va="center")
    a2.set_ylim(-3, 15)
    a2.set_xlabel("time (s)", labelpad=1)
    a2.set_ylabel("robot pitch (deg)", labelpad=1)
    a2.legend(loc="center right", frameon=False, fontsize=6, handlelength=2.2,
              title="max. pitch, time", title_fontsize=6)
    fig.tight_layout(pad=0.3, h_pad=0.4)
    save(fig, out, "fig_scene")


def rq2_fig(out):
    """Per entrance scene: the 12 deg ramp's run against the extra distance via the 1:12
    entrance, and which one G took (as rq2_tradeoff_fig.py, in English)."""
    runs = parse_planner(os.path.join(DATA, "planner.txt"))
    lo, hi = rq2_band(runs)
    pts = []
    for sid, sc in geo.SCENES.items():
        r30, r50, rg = (runs.get((sid, c), (None, None)) for c in ("B30", "B50", "G"))
        if not sid.startswith("E-") or r30[0] != "R_ramp" or r50[0] != "F_steep":
            continue                              # E-closed, E-110: no R-versus-F trade
        pts.append((sc.h, sc.h / math.tan(math.radians(12.0)), r30[1] - r50[1], rg[0] == "R_ramp"))
    cap = 12.0
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    xs = np.array([0, 5.2])
    ax.fill_between(xs, lo * xs, hi * xs, color="#cfe6cf", lw=0,
                    label="switch rate %.2f–%.2f m per m" % (lo, hi))
    mk = {0.3: "o", 0.5: "s", 1.0: "^"}
    for h, m in mk.items():
        sel = [p for p in pts if abs(p[0] - h) < 1e-6]
        for took in (True, False):
            q = [(x, min(d, cap)) for _, x, d, t in sel if t == took]
            if q:
                ax.scatter(*zip(*q), s=16, marker=m, lw=0.8, zorder=3, clip_on=False,
                           color=STY["G"][0] if took else "white", edgecolors=STY["G"][0])
        ax.scatter([], [], s=16, marker=m, color="#777777", label="floor %.2f m" % h)
    off = sum(d > cap for *_, d, _ in pts)
    ax.text(5.15, 0.3, "filled: G took the 1:12 entrance\nhollow: G took the 12° entrance\n"
            "%d detours above %g m drawn at the top" % (off, cap), ha="right", va="bottom",
            fontsize=6)
    ax.set_xlim(0, 5.2)
    ax.set_ylim(0, cap)
    ax.set_xlabel("run of the 12° ramp at the front entrance (m)")
    ax.set_ylabel("detour via the 1:12 entrance (m)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.33, 1.0), frameon=False, fontsize=6)
    fig.tight_layout(pad=0.3)
    save(fig, out, "fig_rq2")
    return pts, (lo, hi)


def sweep_fig(out):
    """Lane G's Nav2 plan takes for every inflation radius and cost scale."""
    lane = {(r["scene"], float(r["inflation_radius"]), float(r["cost_scaling_factor"])): r["route"]
            for r in csv.DictReader(open(os.path.join(DATA, "inflation.csv"), encoding="utf-8"))}
    scenes = ("R-w90", "R-w150", "S1")
    radii = sorted({k[1] for k in lane})
    scales = sorted({k[2] for k in lane})
    fig, ax = plt.subplots(figsize=(3.45, 1.25))
    n = len(scales) + 0.4
    for i, sid in enumerate(scenes):
        for j, r in enumerate(radii):
            for k, s in enumerate(scales):
                got = lane.get((sid, r, s), "")
                ok = got.startswith("A")
                ax.add_patch(plt.Rectangle((j * n + k, -i), 0.92, 0.86, lw=0,
                                           color="#cde2fb" if ok else "#fbd9c4"))
                ax.text(j * n + k + 0.46, -i + 0.43, (got or "-")[0], ha="center", va="center",
                        fontsize=6.5, weight="bold")
        w = next(l for l in geo.SCENES[sid].lanes if l.name.startswith("A")).width
        ax.text(-0.2, -i + 0.43, "lane A %.2f m" % w, ha="right", va="center", fontsize=6.3)
    for j, r in enumerate(radii):
        ax.text(j * n + len(scales) / 2, 1.38, "r = %.2f m" % r, ha="center", fontsize=6.3)
        ax.text(j * n + len(scales) / 2, 0.98, " ".join("%g" % s for s in scales), ha="center",
                fontsize=5.5, color="#555555")
    ax.text(-0.2, 0.98, "scale", ha="right", fontsize=5.5, color="#555555")
    ax.set_xlim(-2.6, len(radii) * n)
    ax.set_ylim(-len(scenes) + 0.9, 1.75)
    ax.axis("off")
    fig.tight_layout(pad=0.1)
    save(fig, out, "fig_sweep")
    return lane


def results(out):
    scene_fig(out)
    pts, band = rq2_fig(out)
    lane = sweep_fig(out)
    # the numbers main.tex states must be what the data says
    assert "%.2f-%.2f" % band == "1.66-1.82", band
    w90 = {(r, s): v for (sc, r, s), v in lane.items() if sc == "R-w90"}
    assert all(v.startswith("B" if r >= 0.4 else "A") for (r, _), v in w90.items()), w90
    print("wrote fig_scene, fig_rq2, fig_sweep to", out, "| RQ2 band %.2f-%.2f," % band,
          len(pts), "entrance scenes")
    return 0


# surapat2_ramp.pcd (recorded 16 Nov 2026, available on request): the boxes
# pcd_slope.py's docstring and pcd_slope_figs.py use for that map
SURAPAT2 = dict(crop=(-40, 15, -15, 25), level=(-24, -15, -8, 6), strip=(-15.5, -7, 1.5, 3.5))


def map_fig(out, pcd, crop=SURAPAT2["crop"], level=SURAPAT2["level"], strip=SURAPAT2["strip"], res=0.2):
    """A real campus ramp in a FAST-LIO map, through pcd_slope.py (the planner's slope layer)."""
    from matplotlib.patches import Rectangle
    import pcd_slope as ps
    P, _ = ps.level(ps.load_pcd(pcd), level)
    x0, x1, y0, y1 = crop
    P = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)]
    P = P[P[:, 2] < 0.2]                                  # pcd_slope.py's --zmax default
    deg, xs, zs, a, b = ps.strip_profile(P, strip, full=True)
    Z, org = ps.floor_grid(P, res)
    _, slope = ps.slope_deg(Z, res)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.45, 3.5), gridspec_kw={"height_ratios": [1.7, 1]})
    ext = [org[0], org[0] + slope.shape[0] * res, org[1], org[1] + slope.shape[1] * res]
    im = a1.imshow(slope.T, origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=20,
                   interpolation="nearest")
    a1.add_patch(Rectangle((strip[0], strip[2]), strip[1] - strip[0], strip[3] - strip[2], fill=False,
                           ec="#eb6834", lw=1.3))
    a1.set_xlim(strip[0] - 12, strip[1] + 9)              # the ramp and its surroundings
    a1.set_ylim(strip[2] - 9, strip[3] + 9)
    a1.set_aspect("equal")
    a1.set_xlabel("x (m)", labelpad=1)
    a1.set_ylabel("y (m)", labelpad=1)
    cb = fig.colorbar(im, ax=a1, fraction=0.04, pad=0.02)
    cb.set_label("slope (deg)", fontsize=7)
    a2.plot(xs, zs, "o", ms=2.5, color="0.35", label="floor height, 0.5 m bins")
    a2.plot(xs, a * xs + b, "-", color="#eb6834", lw=1.2, label="fit: %.1f° (1:%.1f)" % (deg, 1 / abs(a)))
    a2.set_xlabel("x along the ramp strip (m)", labelpad=1)
    a2.set_ylabel("z (m)", labelpad=1)
    a2.legend(loc="upper left", frameon=False, fontsize=6.5)
    fig.tight_layout(pad=0.3, h_pad=0.5)
    save(fig, out, "fig_map")
    print("map ramp %.2f deg (1:%.1f)" % (deg, 1 / abs(a)))
    return 0


def real(d, out):
    lim = json.load(open(os.path.join(d, "limit.json"), encoding="utf-8"))
    default = parse_planner(os.path.join(d, "planner_default.txt"))
    feas = parse_planner(os.path.join(d, "planner_feas.txt"))
    band_d, band_f = rq2_band(default), rq2_band(feas)

    def band_txt(b):
        return "--" if b is None else "%.2f--%.2f" % b

    g_changed = [sid for sid in geo.SCENES if (sid, "G") in default and (sid, "G") in feas
                 and default[sid, "G"][0] != feas[sid, "G"][0]]
    macros = {
        "realThetaMax": "%.1f" % lim["theta_max_deg"], "realLimit": lim["limit"],
        "realThetaTorque": "%.1f" % lim["theta_torque_deg"], "realTorque": "%g" % lim["torque_nm"],
        "realMass": "%g" % lim["mass_kg"], "realRadius": "%g" % lim["wheel_radius_m"],   # 0.0865, not 0.086
        "realCrr": "%.3f" % lim["c_rr"],
        "realBandDefault": band_txt(band_d), "realBandMeasured": band_txt(band_f),
        "realGChanged": str(len(g_changed)), "realGChangedList": ", ".join(g_changed) or "none",
    }
    with open(os.path.join(out, "results_real.tex"), "w", encoding="utf-8") as f:
        f.write("%% generated by sim/tools/paper_figs.py real %s on %s - do not edit by hand\n"
                % (os.path.relpath(d, SIM), date.today()))
        for k, v in macros.items():
            f.write("\\newcommand{\\%s}{%s}\n" % (k, v))

    def cell(runs, sid, c):
        lane, ln = runs.get((sid, c), (None, None))
        return "no path" if lane is None else "%s %.2f" % (LANE.get(lane, lane), ln)

    rows = []
    for sid in TABLE_SCENES:
        if (sid, "G") not in feas:
            continue
        rows.append("%s & %s & %s & %s & %s\\\\" % (
            sid, cell(feas, sid, "B50"), cell(feas, sid, "B30"), cell(default, sid, "G"),
            cell(feas, sid, "G")))
    with open(os.path.join(out, "tab_real.tex"), "w", encoding="utf-8") as f:
        f.write("%% generated by sim/tools/paper_figs.py real - do not edit by hand\n")
        f.write("\\begin{table}[t]\n\\caption{Nav2 plans with the measured "
                "$\\theta_{max}$ = %.1f$^\\circ$ (lane, length in m). G$_{18}$: default "
                "$\\theta_{max}$ = 18$^\\circ$.}\n\\label{tab:real}\n\\centering\n"
                "\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{@{}lllll@{}}\n\\toprule\n"
                "Scene & B50 & B30 & G$_{18}$ & G\\\\\n\\midrule\n" % lim["theta_max_deg"])
        f.write("\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    print("wrote results_real.tex, tab_real.tex to", out)
    print("theta_max %.2f (%s limit), RQ2 band default %s -> measured %s, G changed in %s"
          % (lim["theta_max_deg"], lim["limit"], band_txt(band_d), band_txt(band_f),
             macros["realGChangedList"]))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", nargs="?", default="method", choices=("method", "results", "real", "map"))
    ap.add_argument("dir", nargs="?", help="real: the folder real_results.sh filled · map: the .pcd")
    ap.add_argument("--paper-dir", default=PAPER)
    a = ap.parse_args()
    os.makedirs(a.paper_dir, exist_ok=True)
    if a.what == "real":
        if not a.dir:
            ap.error("real needs DIR")
        return real(a.dir, a.paper_dir)
    if a.what == "results":
        return results(a.paper_dir)
    if a.what == "map":
        if not a.dir:
            ap.error("map needs the .pcd (surapat2_ramp.pcd, available on request)")
        return map_fig(a.paper_dir, a.dir)
    overview(a.paper_dir)
    cost_curve(a.paper_dir)
    print("wrote", a.paper_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
