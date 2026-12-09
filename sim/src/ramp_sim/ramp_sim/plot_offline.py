#!/usr/bin/env python3
"""Figure for the graded-vs-binary comparison. Thai labels where a Thai font
is installed, English otherwise - the numbers are the point either way."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

from ramp_sim.geometry import (RES, SCENES, XMAX, XMIN, YMAX, YMIN, build_elevation,
                           costmap_for, plan, path_stats, run_all,
                           terrain_layers, world_to_rc)

# Thai first, DejaVu behind it: the Thai fonts here carry no Latin glyphs, so
# without the fallback every digit in the figure renders as a box.
_have = {f.name for f in fm.fontManager.ttflist}
_thai = [n for n in ("Noto Sans Thai", "Noto Serif Thai") if n in _have]
plt.rcParams["font.family"] = _thai + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EXT = [XMIN, XMAX, YMIN, YMAX]
COND_STYLE = {"B50": ("#e8453c", "-"), "B30": ("#3b7dd8", "--"), "G": ("#12a150", "-")}


def draw_paths(ax, paths):
    xs = np.arange(XMIN, XMAX, RES)
    ys = np.arange(YMIN, YMAX, RES)
    for cid, path in paths.items():
        col, ls = COND_STYLE[cid]
        if path is None:
            ax.plot([], [], color=col, ls=ls, lw=2.4, label=f"{cid}  ไม่มีเส้นทาง")
            continue
        p = np.array([(xs[c], ys[r]) for r, c in path])
        ax.plot(p[:, 0], p[:, 1], color=col, ls=ls, lw=2.4, label=cid, alpha=0.95)


def lane_labels(ax):
    for lane in SCENES["S1"].lanes:
        ax.text(6.6, lane.yc, f"{lane.name.split('_')[0]}  {lane.deg}°", ha="center", va="center",
                fontsize=9, color="k",
                bbox=dict(fc="white", ec="0.6", alpha=0.85, pad=1.6))
    ax.text(2.15, -6.0, "curb 0.15 m", ha="center", va="center", fontsize=8,
            bbox=dict(fc="white", ec="0.6", alpha=0.85, pad=1.4))


def main():
    X, Y, Z = build_elevation("S1")       # S1 and S2 keep the original field
    slope, step, rough, grade = terrain_layers(Z)
    Xn, Yn, Zn = build_elevation("S2")
    sl_n, st_n, ro_n, gr_n = terrain_layers(Zn)

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.4))

    ax = axes[0, 0]
    im = ax.imshow(Z, origin="lower", extent=EXT, cmap="terrain", vmin=0, vmax=0.35)
    ax.set_title("ระดับความสูง (m)\nทางลาดสามเส้นขึ้นชานพักเดียวกัน สูง 0.30 m")
    lane_labels(ax)
    fig.colorbar(im, ax=ax, fraction=0.03)

    ax = axes[0, 1]
    im = ax.imshow(np.degrees(slope), origin="lower", extent=EXT, cmap="inferno",
                   vmin=0, vmax=22)
    ax.set_title("ความชัน (องศา)\nวัดได้ 4.8 / 12.0 / 20.0 ตรงกับที่สร้าง")
    fig.colorbar(im, ax=ax, fraction=0.03)

    # S1: the money panel
    paths_s1 = {}
    for cid, mode, thr in [("B50", "binary", 0.5), ("B30", "binary", 0.3), ("G", "graded", None)]:
        cm = costmap_for(mode, thr, slope, step, rough, grade)
        paths_s1[cid], _ = plan(cm, world_to_rc(0, 1), world_to_rc(11, 1))
    ax = axes[0, 2]
    cm_g = costmap_for("graded", None, slope, step, rough, grade)
    ax.imshow(cm_g, origin="lower", extent=EXT, cmap="Greys", vmin=0, vmax=254)
    draw_paths(ax, paths_s1)
    ax.plot(0, 1, "ko", ms=7); ax.plot(11, 1, "k*", ms=14)
    ax.set_title("S1 — มีทั้งทางชันน้อยและทางลัดชันมาก\n"
                 "B50 ลัดขึ้น 12° / B30 กับ G เลี่ยงไปใช้ 4.8°")
    ax.legend(loc="lower left", fontsize=9)

    titles = [("B50", "binary", 0.5, "binary (ตามบทความ) tc_thresh 0.5\nทางลาด 4.8° กับ 12° หน้าตาเหมือนกันหมด"),
              ("B30", "binary", 0.3, "binary tc_thresh 0.3\nเข้มขึ้นจน 12° กลายเป็นกำแพง"),
              ("G", "graded", None, "graded (งานวิจัยนี้)\n4.8° เกือบฟรี · 12° มีราคา · 20° ห้ามผ่าน")]
    for k, (cid, mode, thr, ttl) in enumerate(titles):
        ax = axes[1, k]
        cm = costmap_for(mode, thr, slope, step, rough, grade)
        im = ax.imshow(cm, origin="lower", extent=EXT, cmap="viridis", vmin=0, vmax=254)
        ax.set_title(ttl, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.03)
        lane_labels(ax)

    for ax in axes.ravel():
        ax.set_xlim(XMIN, XMAX); ax.set_ylim(YMIN, YMAX)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")

    fig.suptitle("Graded slope cost เทียบกับ binary cost ของ Zheng et al. (ROBIO 2023) — "
                 "planner เดียวกัน ต่างกันแค่ costmap", fontsize=13)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig("ramp_cost_sim.png", dpi=125)
    print("wrote ramp_cost_sim.png")

    # S2 as its own small figure: the case that kills the strict threshold
    fig2, ax = plt.subplots(figsize=(7.2, 5.6))
    cm_g2 = costmap_for("graded", None, sl_n, st_n, ro_n, gr_n)
    ax.imshow(cm_g2, origin="lower", extent=EXT, cmap="viridis", vmin=0, vmax=254)
    paths_s2 = {}
    for cid, mode, thr in [("B50", "binary", 0.5), ("B30", "binary", 0.3), ("G", "graded", None)]:
        cm = costmap_for(mode, thr, sl_n, st_n, ro_n, gr_n)
        paths_s2[cid], _ = plan(cm, world_to_rc(0, 1), world_to_rc(11, 1))
    draw_paths(ax, paths_s2)
    ax.plot(0, 1, "ko", ms=7); ax.plot(11, 1, "k*", ms=14)
    ax.set_xlim(XMIN, XMAX); ax.set_ylim(YMIN, YMAX)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title("S2 — ลบทางลาดชันน้อยออก เหลือแต่ 12°\n"
                 "B30 หาเส้นทางไม่เจอเลย · G ยอมขึ้นเพราะไม่มีทางเลือก")
    ax.legend(loc="lower left", fontsize=9)
    fig2.tight_layout()
    fig2.savefig("ramp_cost_sim_S2.png", dpi=125)
    print("wrote ramp_cost_sim_S2.png")


def cases_figure(sids, fname, title, ncols=3):
    """One panel per scene: G's cost map with all three conditions' offline
    paths. The tables in RESULTS.md come from Nav2; this is the picture."""
    from ramp_sim.geometry import CONDITIONS, extent, goal_of
    rows = -(-len(sids) // ncols)
    fig, axes = plt.subplots(rows, ncols, figsize=(5.6 * ncols, 5.2 * rows), squeeze=False)
    for ax, sid in zip(axes.ravel(), sids):
        sc = SCENES[sid]
        _, _, x0, x1, y0, y1 = extent(sc)
        X, Y, Z = build_elevation(sc)
        slope, step, rough, grade = terrain_layers(Z)
        ax.imshow(costmap_for("graded", None, slope, step, rough, grade), origin="lower",
                  extent=[x0, x1, y0, y1], cmap="Greys", vmin=0, vmax=254)
        xs, ys = np.arange(x0, x1, RES), np.arange(y0, y1, RES)
        for cid, mode, thr in CONDITIONS:
            path, _ = plan(costmap_for(mode, thr, slope, step, rough, grade),
                           world_to_rc(*sc.start, sc), world_to_rc(*goal_of(sc), sc))
            col, ls = COND_STYLE[cid]
            if path is None:
                ax.plot([], [], color=col, ls=ls, lw=2, label=f"{cid}  ไม่มีเส้นทาง")
            else:
                q = np.array([(xs[c], ys[r]) for r, c in path])
                ax.plot(q[:, 0], q[:, 1], color=col, ls=ls, lw=2, label=cid)
        ax.plot(*sc.start, "ko", ms=6); ax.plot(*goal_of(sc), "k*", ms=12)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        ax.set_title(f"{sid} — {sc.desc}", fontsize=10)
        ax.legend(loc="lower left", fontsize=8)
    for ax in axes.ravel()[len(sids):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fname, dpi=110)
    print("wrote", fname)


if __name__ == "__main__":
    main()
    cases_figure(["R-ang10", "R-h50", "R-h100", "R-w150", "R-w90", "R-n2"], "ramp_cases.png",
                 "case ทางลาด — เปลี่ยนทีละปัจจัยจาก S1 · พื้นหลัง = costmap ของ G (เข้ม = แพง)")
    cases_figure(["D0", "D-w86", "D-t13", "D-t20", "D-closed"], "door_cases.png",
                 "case ประตู — กำแพงมีสองทางเข้า เปลี่ยนทีละปัจจัยที่ประตู 1")
    # E-h100-D4.5 rather than D6: at D6 the two entrances cost within 2.4 % of
    # each other and the offline planner, unlike Nav2's, tips to R
    cases_figure(["E-D2", "E-D3", "E-h50-D3", "E-h50-D4", "E-h100-D4.5", "E-h100-D9",
                  "E-closed", "E-110"], "entrance_cases.png",
                 "RQ2 เลือกทางเข้า — F ตรงหน้า 12° · R ด้านข้าง 1:12 ห่าง D m · พื้นอาคารสูง 0.30 / 0.50 / 1.00 m",
                 ncols=4)
