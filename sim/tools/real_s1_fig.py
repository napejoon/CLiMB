#!/usr/bin/env python3
"""Real S1: the paths the robot's planner gives on the G and on the B50 grid, as a figure
and a table.

DIR holds cost_G.yaml (real_costmap.py cost) and the paths real_plan_check.py wrote with
the prefixes plan_G and plan_B50 (plan_G.K.path.csv, plan_B50.K.path.csv). The table says
which surveyed ramp each path crosses; the figure draws the pair --plan.

--drives adds the paths the robot drove (TODO_TH.md item 9): bags named ramp_<date>_s1_<G|B50>_<n>
with the robot's pose in the map frame on real_costmap.POSE_TOPIC. The table says which ramp the
robot's centre crossed and which ramp its sides (HALF_WIDTH either side) touched; the figure
draws them thin under the planned pair. From the other topics of the bag, where recorded: the
ramps the bag's own /plan messages crossed (one ramp, the centre's, unless the planner changed
ramp or the robot left its plan), the travel time from the first to the last non-zero /cmd_vel,
the mean speed, and the peak pitch from /livox/imu (climb_pitch.imu_pitch: the bag must start
with the robot at rest; /odom says where the rest ends). PROTOCOL_TH.md 7.2 says what each is for.

  python3 real_s1_fig.py DIR --ramps ramps.json --out fig.png [--plan 1] [--view X0 X1 Y0 Y1] [--size W H]
                         [--drives BAG ...] [--drives-csv drives.csv]
  python3 test_real_s1_drives.py        # the drive measures on synthetic tracks
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np

import climb_pitch as cp
import real_costmap as rc
import real_plan_check as rpc

INK ={"G": ("#0072B2", "-", "graded cost G"), "B50": ("#D55E00", (0, (4, 2)), "binary cost B50")}
HALF_WIDTH = 0.25           # m, Steve's body either side of base_link (TODO_TH.md item 9)
FRONT, REAR = 0.39, 0.15    # m, the body ahead of and behind base_link: the footprint in the robot's Nav2 parameters
STEP = 0.20                 # m between the points a driven length is summed over
NEUTRAL, FACTOR = 50, 0.8   # NavFn COST_NEUTRAL, COST_FACTOR: a cell costs 50 + 0.8 x its costmap cost
DRIVE_COLUMNS = ["drive", "cond", "time_s", "length_m", "speed_mps", "end_x", "end_y", "plan", "centre",
                 "sides", "pitch_deg", "imu_drift_deg", "entry_skew_deg", "side_margin_m", "cost_G_m"]


def footprint(r):
    """(a, u, n, w, run) of a surveyed ramp: foot point a, unit vectors along the foot and
    uphill, width and ground length. The conventions are real_costmap.survey_heights'."""
    a, b = np.asarray(r["foot"], float)
    w = float(np.linalg.norm(b - a))
    u = (b - a) / w
    run = r["length_m"] * math.cos(math.radians(sum(r["angle_deg"]) / 2))
    return a, u, np.array([-u[1], u[0]]), w, run


def crossed(path, ramps):
    """Names of the ramps the path has a point on."""
    out = []
    for r in ramps:
        a, u, n, w, run = footprint(r)
        along, up = (path - a) @ u, (path - a) @ n
        if ((along >= 0) & (along <= w) & (up >= 0) & (up <= run)).any():
            out.append(r["name"])
    return out


def sides(path, half=HALF_WIDTH):
    """The two lines HALF_WIDTH left and right of a path."""
    d = np.gradient(path, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    n = np.c_[-d[:, 1], d[:, 0]]
    return path + half * n, path - half * n


def drive_summary(xy, ramps, plan=None):
    """What one driven track says: its length, the ramp its centre crossed, every ramp its centre
    or sides touched, and the ramp the plan crossed."""
    q = thin(xy)
    left, right = sides(xy)
    return dict(path=q, length_m=float(np.hypot(*np.diff(q, axis=0).T).sum()), centre=crossed(xy, ramps),
                sides=sorted(set(crossed(left, ramps)) | set(crossed(right, ramps)) | set(crossed(xy, ramps))),
                plan=crossed(plan, ramps) if plan is not None else [])


def entry(track, r, half=HALF_WIDTH, step=0.02):
    """How a drive took the ramp r, from pose samples (x, y, yaw): (skew_deg, margin_m), or None
    when base_link was never on the ramp. skew: the heading minus the ramp's uphill direction where
    base_link first is on the ramp, + to the left. margin: the least distance from the body's two
    sides (`half` left and right, from REAR behind to FRONT ahead of base_link) to the ramp's
    nearer side edge, over every point of a side that is between the foot line and the top line;
    below zero when a side is past the edge there.
    ponytail: read off straight lines between the poses (up to 0.2 m apart), so a
    turn between two poses is missed; /tf with /odom would give the track at 50 Hz."""
    a, u, n, w, run = footprint(r)
    at = np.r_[0, np.cumsum(np.maximum(np.ceil(np.hypot(*np.diff(track[:, :2], axis=0).T) / step), 1))]
    k = np.arange(at[-1] + 1)
    p = np.c_[np.interp(k, at, track[:, 0]), np.interp(k, at, track[:, 1])] - a
    yaw = np.interp(k, at, np.unwrap(track[:, 2]))
    on = (p @ u >= 0) & (p @ u <= w) & (p @ n >= 0) & (p @ n <= run)
    if not on.any():
        return None
    skew = math.degrees(yaw[np.argmax(on)] - math.atan2(n[1], n[0]))
    ahead, left = np.c_[np.cos(yaw), np.sin(yaw)], np.c_[-np.sin(yaw), np.cos(yaw)]
    margin = np.inf
    for xb in np.linspace(-REAR, FRONT, 10):
        for yb in (half, -half):
            q = p + xb * ahead + yb * left
            near = np.minimum(q @ u, w - q @ u)[(q @ n >= 0) & (q @ n <= run)]
            margin = min(margin, near.min()) if len(near) else margin
    return (skew + 180) % 360 - 180, float(margin)


def thin(xy, step=STEP):
    """The track with a point only every `step` m or more, its last sample kept. Summed over these,
    the pose noise of a standing robot adds no length (test_real_s1_drives.py)."""
    keep = [0]
    for i in range(1, len(xy)):
        if np.hypot(*(xy[i] - xy[keep[-1]])) >= step:
            keep.append(i)
    last = len(xy) - 1
    if keep[-1] != last:
        keep = (keep[:-1] if len(keep) > 1 else keep) + [last]
    return xy[keep]


def path_price(path, occ, org, res=2 * rc.RES, step=0.01):
    """What a grid adds over free floor along a path, in metres of free floor: NavFn's cost of a cell,
    floor(50 + 0.8 x the static layer's 0..254 of real_plan_check.static_cost), less the 50 of a free
    cell, over 50, summed over `step` m pieces of the straight lines between the points. The grid's
    own cost only, no inflation. nan where the path meets a lethal or unknown cell or leaves the grid."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    at = np.arange(step / 2, s[-1], step)
    r = np.floor((np.interp(at, s, path[:, 1]) - org[1]) / res).astype(int)
    c = np.floor((np.interp(at, s, path[:, 0]) - org[0]) / res).astype(int)
    if ((r < 0) | (r >= occ.shape[0]) | (c < 0) | (c >= occ.shape[1])).any():
        return math.nan
    cost = rpc.static_cost(occ[r, c])
    if (cost >= 254).any():
        return math.nan
    return float(((np.floor(NEUTRAL + FACTOR * cost) - NEUTRAL) / NEUTRAL).sum() * step)


def moving_time(t, v, eps=0.01):
    """Seconds from the first to the last velocity command above eps (m/s or rad/s); None without one."""
    on = np.nonzero(np.abs(v) > eps)[0]
    return float(t[on[-1]] - t[on[0]]) if len(on) else None


def write_drives(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DRIVE_COLUMNS, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_drive(bag):
    """One S1 bag: the pose track (x, y, yaw, map frame), the points of every plan (xy), the velocity
    commands (s, size), the IMU (s, gyro, acc) and the wheel odometry (s on the IMU's clock, x, y;
    None without /odom). What else the bag lacks comes back empty."""
    pose, plan, cmd, imu, whl, late = [], [], [], [], [], []
    for topic, _, m, t in rc.bag_messages(bag, [rc.POSE_TOPIC, "/plan", "/cmd_vel", "/livox/imu", "/odom"]):
        if topic == "/odom":
            whl.append((t * 1e-9, m.pose.pose.position.x, m.pose.pose.position.y))
        elif topic == rc.POSE_TOPIC:
            q = m.pose.pose.orientation
            pose.append((m.pose.pose.position.x, m.pose.pose.position.y, 2 * math.atan2(q.z, q.w)))
        elif topic == "/plan":                  # every plan, so a replan onto the other ramp shows
            plan += [(q.pose.position.x, q.pose.position.y) for q in m.poses]
        elif topic == "/cmd_vel":
            tw = getattr(m, "twist", m)         # Twist or TwistStamped
            cmd.append((t * 1e-9, max(abs(tw.linear.x), abs(tw.angular.z))))
        else:
            a, w = m.linear_acceleration, m.angular_velocity
            imu.append((cp.stamp(m.header), w.x, w.y, w.z, a.x, a.y, a.z))
            late.append(t * 1e-9 - cp.stamp(m.header))
    if len(pose) < 2:
        raise SystemExit(f"{bag}: no {rc.POSE_TOPIC} - record the robot's pose with the S1 drive")
    whl = np.array(sorted(whl)) - [np.median(late), 0, 0] if whl and late else None
    return np.array(pose), np.array(plan) if plan else None, np.array(cmd), np.array(sorted(imu)), whl


def read_costmap(bag):
    """The global costmap the robot published last before it first moved in a drive, the one it planned
    on: (grid of 0..100 with -1 for unknown, row 0 at the origin; origin (x, y); cell size)."""
    msgs = sorted(((t, topic, m) for topic, _, m, t in rc.bag_messages(bag, ["/global_costmap/costmap", "/cmd_vel"])),
                  key=lambda x: x[0])
    last = None
    for _, topic, m in msgs:
        if topic == "/cmd_vel":
            tw = getattr(m, "twist", m)
            if max(abs(tw.linear.x), abs(tw.angular.z)) > 0.01:
                break
        else:
            last = m
    if last is None:
        raise SystemExit(f"{bag}: no /global_costmap/costmap before the robot moved")
    i = last.info
    grid = np.asarray(last.data, dtype=np.int16).reshape(i.height, i.width)
    return grid, (i.origin.position.x, i.origin.position.y), i.resolution


def from_the_foot(d, pitch, rise=1.0):
    """Distance d (m) counted from the last sample before the pitch's peak below `rise` deg: where
    the climb to the peak began, so climbs of different drives line up."""
    k = int(np.argmax(pitch))
    below = np.flatnonzero(pitch[:k] < rise)
    return d - d[below[-1] if len(below) else 0]


def drive_pitch(bag):
    """(m driven by the wheel odometry, pitch deg from the gyro) at every IMU sample of a drive."""
    _, _, _, imu, whl = read_drive(bag)
    t = imu[:, 0] - imu[0, 0]
    tw = whl[:, 0] - imu[0, 0]
    p = cp.imu_pitch(t, imu[:, 1:4], imu[:, 4:7], cp.moving_span(tw, whl[:, 1:3]))[0]
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(whl[:, 1:3], axis=0).T))]
    return np.interp(t, tw, run), p


def pitch_figure(a, bags):
    """--pitch: the gyro's pitch of every drive against the distance from the foot of its climb."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=a.size)
    for b in bags:
        c = re.search(r"_s1_(G|B50)_", os.path.basename(os.path.normpath(b))).group(1)
        d, p = drive_pitch(b)
        x = from_the_foot(d, p)
        keep = (x > -0.4) & (x < 1.6)
        ax.plot(x[keep], p[keep], color=INK[c][0], ls=INK[c][1], lw=0.7)
        print("%-4s %s peak %.1f deg" % (c, os.path.basename(os.path.normpath(b)), p.max()))
    ax.axhline(0, color="#999999", lw=0.5)
    ax.set_xlim(-0.4, 1.6)
    ax.set_xlabel("distance driven from the foot of the climb (m)")
    ax.set_ylabel("pitch (\N{DEGREE SIGN})")
    ax.legend(handles=[Line2D([], [], color=INK[k][0], ls=INK[k][1], lw=1.0, label="%s, 5 drives" % k) for k in INK],
              loc="upper right", frameon=False, fontsize=6)
    fig.savefig(a.pitch, dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("wrote", a.pitch)


def drives_table(bags, ramps, grid_g=None):
    """One row per drive (DRIVE_COLUMNS), printed, and {bag name: (condition, track)} for the figure.
    grid_g, (occupancy, origin) of G's grid, prices every driven track on it (path_price)."""
    rows, tracks = [], {}
    print("\ncond drive                              time     length  speed  pitch   skew  margin  cost G  plan crossed    centre crossed  sides touched")
    for b in bags:
        name = os.path.basename(os.path.normpath(b))
        m = re.search(r"_s1_(G|B50)_", name)
        if not m:
            raise SystemExit(f"{b}: name must contain _s1_G_ or _s1_B50_ (TODO_TH.md item 9)")
        pose, plan, cmd, imu, whl = read_drive(b)
        d = drive_summary(pose[:, :2], ramps, plan)
        row = dict(drive=name, cond=m.group(1), length_m="%.2f" % d["length_m"], end_x="%.2f" % d["path"][-1, 0],
                   end_y="%.2f" % d["path"][-1, 1], plan=" + ".join(d["plan"]), centre=" + ".join(d["centre"]),
                   sides=" + ".join(d["sides"]))
        took = entry(pose, next(r for r in ramps if r["name"] == d["centre"][0])) if len(d["centre"]) == 1 else None
        if took:                                # one ramp only: on two there is no one entry to speak of
            row.update(entry_skew_deg="%+.1f" % took[0], side_margin_m="%.2f" % took[1])
        if grid_g is not None:                  # the thinned track: a standing robot's pose noise adds nothing
            row.update(cost_G_m="%.2f" % path_price(d["path"], *grid_g))
        secs = moving_time(cmd[:, 0], cmd[:, 1]) if len(cmd) else None
        if secs:
            row.update(time_s="%.1f" % secs, speed_mps="%.2f" % (d["length_m"] / secs))
        else:
            print(f"  {name}: no /cmd_vel above zero - no travel time", file=sys.stderr)
        if len(imu) > 50:
            if whl is None:
                print(f"  {name}: no /odom - the rest is found by the gyro alone, which takes a straight "
                      "drive for rest", file=sys.stderr)
            try:                                # zero and gyro bias from the rest before the goal is sent
                span = cp.moving_span(whl[:, 0] - imu[0, 0], whl[:, 1:3]) if whl is not None else None
                p, _, drift, _, _ = cp.imu_pitch(imu[:, 0] - imu[0, 0], imu[:, 1:4], imu[:, 4:7], span)
                row.update(pitch_deg="%.1f" % p.max(), imu_drift_deg="" if drift is None else "%.2f" % drift)
            except ValueError as e:
                print(f"  {name}: no pitch - {e}", file=sys.stderr)
        print("%-4s %-34s %5s s  %6s  %5s  %5s  %5s  %6s  %6s  %-14s  %-14s  %s%s"
              % (row["cond"], name, row.get("time_s", "--"), row["length_m"], row.get("speed_mps", "--"),
                 row.get("pitch_deg", "--"), row.get("entry_skew_deg", "--"), row.get("side_margin_m", "--"),
                 row.get("cost_G_m", "--"),
                 row["plan"] or "none", row["centre"] or "none", row["sides"] or "none",
                 "   <- plan and centre differ" if d["plan"] and d["plan"] != d["centre"] else ""))
        rows.append(row)
        tracks[name] = (row["cond"], d["path"])
    return rows, tracks


def deg(name):
    return name.replace(" deg", "\N{DEGREE SIGN}")


def costmap_figure(a, ramps, paths, driven):
    """Two panels, G above B50: the global costmap the robot planned on before the first drive of the
    condition (--costmaps, read_costmap), the surveyed ramps, the condition's drives, and the pair
    --plan of both conditions (the panel's own thick, the other thin), each labelled with its length
    plus its slope cost S on the condition's own grid (path_price); the lesser in bold."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 1, figsize=a.size, sharex=True)
    x0, x1, y0, y1 = a.view
    centre_y = np.mean([np.mean(r["foot"], 0)[1] for r in ramps])
    box = dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85)
    for ax, c, bag in zip(axes, INK, a.costmaps):
        occ = rc.read_base(os.path.join(a.dir, "cost_%s.yaml" % c))
        cm, org, res = read_costmap(bag)
        ax.set_facecolor("#e9e2cf")                             # unknown cells (-1) show through
        im = ax.imshow(np.ma.masked_less(cm, 0), origin="lower", cmap="Greys", vmin=0, vmax=100, interpolation="nearest",
                       extent=[org[0], org[0] + cm.shape[1] * res, org[1], org[1] + cm.shape[0] * res])
        for r in ramps:                                         # upper ramp labelled up left, lower ramp down right
            p0, u, n, w, run = footprint(r)
            q = np.array([p0, p0 + w * u, p0 + w * u + run * n, p0 + run * n, p0])
            ax.plot(q[:, 0], q[:, 1], color="#1f1f1f", lw=0.7, ls=(0, (3, 2)))
            up = q[:4].mean(0)[1] > centre_y
            ax.annotate(deg(r["name"]) + " ramp", q[:4].mean(0), (p0[0] - 1.0, y1 - 0.3) if up else (p0[0] + 2.3, y0 + 0.25),
                        ha="center", va="center", bbox=box, arrowprops=dict(arrowstyle="-", color="#1f1f1f", lw=0.6))
        for name, (cond, p) in sorted(driven.items()):
            if cond == c:
                ax.plot(p[:, 0], p[:, 1], color=INK[c][0], lw=0.5, alpha=0.6)
        cost = {}
        for k, (color, ls, label) in INK.items():
            p = paths[k, a.plan]
            length, s = float(np.hypot(*np.diff(p, axis=0).T).sum()), path_price(p, *occ)
            cost[k] = (length + s, length, s, p)
            ax.plot(p[:, 0], p[:, 1], color=color, ls=ls, lw=1.5 if k == c else 0.8, alpha=1.0 if k == c else 0.8)
        lx = 7.0                                                # each label beside its route, past the ramps:
        y_at = {k: v[3][np.argmin(np.abs(v[3][:, 0] - lx)), 1] for k, v in cost.items()}   # upper route above
        for k, (total, length, s, p) in cost.items():
            at = (lx, y_at[k])
            above = y_at[k] == max(y_at.values())
            length, s = round(length, 2), round(s, 2)           # so that the printed sum adds up
            ax.annotate("%.2f + %.2f = %.2f m" % (length, s, length + s), at, (0, 6 if above else -15), textcoords="offset points",
                        ha="center", va="bottom" if above else "top", fontsize=6, bbox=box,
                        fontweight="bold" if total == min(v[0] for v in cost.values()) else "normal")
        ax.set_title("%s: route cost = length + S" % INK[c][2], loc="left", fontsize=7, pad=2)
        goal = paths[c, a.plan][-1]
        ax.plot(goal[0], goal[1], "s", color="#1f1f1f", ms=3.5)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_ylabel("map y (m)")
    axes[-1].set_xlabel("map x (m)")
    handles = [Line2D([], [], color=INK[k][0], ls=INK[k][1], lw=1.5, label="%s plan" % k) for k in INK]
    handles.append(Line2D([], [], color="#555555", lw=0.5, label="drives"))
    axes[-1].legend(handles=handles, loc="lower left", frameon=False, handlelength=2.2, fontsize=6)
    cb = fig.colorbar(im, ax=list(axes), fraction=0.035, pad=0.02)
    cb.set_label("global costmap (0\N{EN DASH}100)")
    fig.savefig(a.out, dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("wrote", a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--ramps", required=True, help="the survey real_costmap.py survey took")
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", type=int, default=1, help="the start-goal pair to draw")
    ap.add_argument("--view", type=float, nargs=4, default=(2.0, 8.6, -2.3, 2.5), metavar=("X0", "X1", "Y0", "Y1"))
    ap.add_argument("--size", type=float, nargs=2, default=(3.45, 2.55), metavar=("W", "H"), help="inches")
    ap.add_argument("--drives", nargs="*", default=[], help="S1 bags (ramp_<date>_s1_<G|B50>_<n>)")
    ap.add_argument("--drives-csv", help="write the table of the drives here")
    ap.add_argument("--costmaps", nargs=2, metavar=("G_BAG", "B50_BAG"),
                    help="draw instead two panels on the global costmaps of these drives (costmap_figure)")
    ap.add_argument("--pitch", metavar="OUT", help="draw only the pitch of the --drives here (pitch_figure)")
    a = ap.parse_args()
    if a.pitch:
        return pitch_figure(a, [p for b in a.drives for p in (sorted(glob.glob(b)) or [b])])
    G, org = rc.read_base(os.path.join(a.dir, "cost_G.yaml"))
    with open(a.ramps, encoding="utf-8") as f:
        ramps = json.load(f)["ramps"]
    res = 2 * rc.RES
    paths = {}
    for c in INK:
        for f in glob.glob(os.path.join(a.dir, "plan_%s.*.path.csv" % c)):
            paths[c, int(os.path.basename(f).split(".")[1])] = np.loadtxt(f, delimiter=",", skiprows=1)
    print("cond plan  start            goal             length  ramp crossed      highest G occupancy on the path")
    for (c, k), p in sorted(paths.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        occ = [G[int((y - org[1]) / res), int((x - org[0]) / res)] for x, y in p]
        print("%-4s %4d  (%5.2f, %5.2f)  (%5.2f, %5.2f)  %6.2f  %-16s  %d"
              % (c, k, p[0, 0], p[0, 1], p[-1, 0], p[-1, 1], float(np.hypot(*np.diff(p, axis=0).T).sum()),
                 " + ".join(crossed(p, ramps)) or "none", max(occ)))
    bags = [p for b in a.drives for p in (sorted(glob.glob(b)) or [b])]     # a Windows shell leaves * to us
    rows, driven = drives_table(bags, ramps, (G, org)) if bags else ([], {})
    if a.drives_csv:
        write_drives(rows, a.drives_csv)
        print("wrote", a.drives_csv)
    if a.costmaps:
        return costmap_figure(a, ramps, paths, driven)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    plt.rcParams.update({"font.size": 7 if a.size[0] < 5 else 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=a.size)
    ax.set_facecolor("#1f1f1f")                     # lethal cells
    grey = ListedColormap(["#ffffff"] + [plt.cm.Greys(0.25 + 0.5 * i / 98) for i in range(99)])
    ax.imshow(np.where(G >= 100, np.nan, G.astype(float)), origin="lower", cmap=grey, vmin=0, vmax=99,
              extent=[org[0], org[0] + G.shape[1] * res, org[1], org[1] + G.shape[0] * res], interpolation="nearest")
    x0, x1, y0, y1 = a.view
    for i, r in enumerate(ramps):
        p0, u, n, w, run = footprint(r)
        q = np.array([p0, p0 + w * u, p0 + w * u + run * n, p0 + run * n, p0])
        ax.plot(q[:, 0], q[:, 1], color="#1f1f1f", lw=0.7, ls=(0, (3, 2)))
        mid = q[:4].mean(0)                         # label in the open floor before the ramps, lower ramp below
        side = 1 if mid[1] > np.mean([np.mean(rr["foot"], 0)[1] for rr in ramps]) else -1
        ax.annotate(r["name"].replace(" deg", "\N{DEGREE SIGN}") + " ramp", mid, (p0[0] - 1.2, mid[1] + side * 0.75),
                    ha="center", va="center", arrowprops=dict(arrowstyle="-", color="#1f1f1f", lw=0.6))
    for name, (c, p) in sorted(driven.items()):
        ax.plot(p[:, 0], p[:, 1], color=INK[c][0], lw=0.6, alpha=0.6,
                label="driven (%s)" % c if not any(k < name and v[0] == c for k, v in driven.items()) else None)
    for c, (color, ls, label) in INK.items():
        p = paths[c, a.plan]
        ax.plot(p[:, 0], p[:, 1], color=color, ls=ls, lw=1.6, label=label)
    for p, marker, name in ((paths["G", a.plan][0], "o", "start"), (paths["G", a.plan][-1], "s", "goal")):
        if x0 < p[0] < x1 and y0 < p[1] < y1:
            ax.plot(p[0], p[1], marker, color="#1f1f1f", ms=4)
            ax.annotate(name, p, (0, 6), textcoords="offset points", ha="center")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("map x (m)")
    ax.set_ylabel("map y (m)")
    # lower right, on the open upper floor past the ramps: clear of the walls, the goal and its label
    ax.legend(loc="lower right", bbox_to_anchor=(x1, y0 + 0.05), bbox_transform=ax.transData, frameon=False, handlelength=2.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(a.out, dpi=300 if a.size[0] < 5 else 110)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
