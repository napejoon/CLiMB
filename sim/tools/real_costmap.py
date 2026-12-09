#!/usr/bin/env python3
"""Nav2 cost grids for the real robot from LiDAR points, with the cost of the sim.

One cost definition: ramp_sim.geometry (terrain_layers, occupancy). What this file adds
is the elevation that cost reads, measured on the real floor.

Why not the saved FAST-LIO map (measured on F4_2ndFloor_ramp.pcd, 3 Dec 2026): 12 % of
its 5 cm cells hold a floor point, the corridor floor is bowed by 1.3 to 2.6 deg, and the
65 mm rise to the upper floor reads about 100 mm. A 65 mm ramp needs heights good to a
centimetre, so they come from raw scans taken while the robot stands still:

  1. floor: the level plane in the scan that lies the LiDAR's mount height below it,
     the floor the robot stands on. A height is a distance above it, so neither the
     LiDAR's tilt nor SLAM drift in z enters. A scan without that plane is refused.
  2. 5 cm grid in the map frame (the robot's pose on POSE_TOPIC): the median height per cell of
     the points up to 0.30 m above the floor. A cell with points from 0.30 to 1.80 m
     is an obstacle.
  3. ramp_sim.geometry.terrain_layers and occupancy: G and B50, 0..100.
  4. max over 2x2 cells gives the Nav2 grid's 0.1 m, written as a map_server "raw" PGM.
     A cell nothing was seen in is free, unless the grid it replaces has an obstacle there.

Nothing here runs while the robot drives. The result is a static grid that
the robot's Nav2 loads as its 2D map, like the grid it loads already.

ponytail: a bare edge of 65 mm is not vetoed. A point's height is good to 17 mm at 6 m,
so after the averaging that a ramp needs the edge reads as a slope of 10 to 15 deg: G
prices it, B50 leaves it free, and neither should let Steve at it. Close every bare
edge with something taller than 0.30 m, which the obstacle rule and the robot's own
obstacle layers both see; the sim's scenes have walls there. Upgrade: a veto on abrupt
level changes, once the heights are good to a few millimetres.

Where a scan cannot give the heights, `survey` puts a hand survey in their place. F4, 7 Dec
2026: from 7.5 m the two 69 mm ramps read twice too steep, because rays just below a
ramp's foot and just above its top return the ramp's range (PROTOCOL_TH.md 5.3). Inside
the survey's box the floor heights become the lower floor, the upper floor past the step
line, and each ramp as the surface through its foot at the angles measured on its two side
edges. The scan still says where the ramps are and what is an obstacle.

  python3 real_costmap.py scan BAG --base floor0_map.yaml --start 35 --dur 60 --out a.npz
  python3 real_costmap.py survey a.npz --ramps ramps.json --out a_survey.npz
  python3 real_costmap.py pcd MAP.pcd --base floor0_map.yaml --roi X0 X1 Y0 Y1 --out m.npz
  python3 real_costmap.py base MAP.pcd --base floor0_map.yaml --level X0 X1 Y0 Y1 --out NEW.pgm
  python3 real_costmap.py cost a.npz [b.npz ...] --base floor0_map.yaml --limit limit.json --out DIR
  python3 real_costmap.py params nav2_params.yaml nav2_params_graded.yaml
  python3 real_costmap.py selftest
"""
import argparse
import copy
import json
import math
import os
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "ramp_sim"))
from ramp_sim import geometry as g  # noqa: E402  one cost definition

g.GRADE_MIN_LEN = 0.54        # Steve's footprint length, x -0.15..0.39 (the robot's Nav2 footprint)
RES = g.RES                   # 0.05 m, the grid the cost is defined on
# The robot's pose in the map frame (geometry_msgs/PoseWithCovarianceStamped). Set
# CLIMB_POSE_TOPIC to the topic your own localisation publishes.
POSE_TOPIC = os.environ.get("CLIMB_POSE_TOPIC", "/pose")
FLOOR_BAND = (-0.15, 0.30)    # m above the floor: what the robot drives on or steps over
TALL = (0.30, 1.80)           # m above the floor: an obstacle; 1.80 is the upper bound of the robot's 2D map
MAX_TILT = 15.0               # deg, a plane further from level than this is not a floor
MIN_PTS = 3                   # points for one elevation value
MIN_TALL = 3                  # points in TALL for an obstacle cell
CONDITIONS = (("G", "graded", None), ("B50", "binary", 0.5))


# --- floor plane -------------------------------------------------------------
def refine(S, n, d, tol):
    """Least-squares plane through the points within tol of (n, d), four rounds."""
    for _ in range(4):
        Q = S[np.abs(S @ n + d) < tol]
        if len(Q) < 50:
            raise FloorError("floor fit lost its points (%d left)" % len(Q))
        c = Q.mean(0)
        v = np.linalg.svd(Q - c, full_matrices=False)[2][2]
        n = v if v[2] >= 0 else -v
        d = -float(c @ n)
    return n, d


def flat_columns(P, cell=0.10, spread=0.20):
    """The points of the 10 cm columns whose points span under 20 cm in z: floors and
    ramps, not walls. In a corridor most returns are wall, and a level slice through
    two walls holds more points than the floor does."""
    ij = np.floor(P[:, :2] / cell).astype(np.int64)
    ij -= ij.min(0)
    flat = ij[:, 0] * (int(ij[:, 1].max()) + 1) + ij[:, 1]
    zmin = np.full(int(flat.max()) + 1, np.inf)
    zmax = np.full(int(flat.max()) + 1, -np.inf)
    np.minimum.at(zmin, flat, P[:, 2])
    np.maximum.at(zmax, flat, P[:, 2])
    return P[(zmax - zmin)[flat] < spread]


class FloorError(Exception):
    """The floor could not be told from the scan. The message says what was found."""


def fit_floor(P, tol=0.03, rng=None, expect=None):
    """(n, d) of the floor: the height of a point above it is P @ n + d.

    Walls are dropped first (flat_columns). A well-supported near-level plane of the rest
    gives the direction of up. Along it the points stack into one peak per floor level.

    expect is the sensor's height above the floor the robot stands on (the mount height
    of the TF tree). With it every tilt up to 5 deg per axis is tried in 0.25 deg steps,
    the planes are those within 10 cm of that distance, and the floor is the peak nearest
    to it. A room full of tables has level planes that hold more points than its floor
    (lab bag of 3 Dec 2026: the floor was 1.5 % of the points, and a search without
    expect returned a plane 8 cm below the sensor). A floor further than 3 cm from expect
    is refused.

    Without expect (a saved map, whose sensor height is not known) the plane comes from
    random triples and the floor is the lowest peak that holds at least 30 % of the
    tallest one. With expect a peak counts from 10 %."""
    rng = rng or np.random.default_rng(0)
    P = flat_columns(P)
    S = np.asarray(P if len(P) <= 60000 else P[rng.choice(len(P), 60000, replace=False)], float)
    best = (-1, None, 0.0)
    if expect is None:
        cos_max, reach = math.cos(math.radians(MAX_TILT)), 1.0
        for _ in range(400):
            a, b, c = S[rng.choice(len(S), 3, replace=False)]
            n = np.cross(b - a, c - a)
            ln = np.linalg.norm(n)
            if ln < 1e-6:
                continue
            n = n / ln if n[2] >= 0 else -n / ln
            if n[2] < cos_max:
                continue
            cnt = int((np.abs((S - a) @ n) < tol).sum())
            if cnt > best[0]:
                best = (cnt, n, -float(a @ n))
    else:
        reach = 0.12                                 # a floor level, not the furniture
        tans = np.tan(np.radians(np.arange(-5.0, 5.01, 0.25)))
        bins = np.arange(-expect - 0.10, -expect + 0.10 + 1e-9, 0.01)
        for a in tans:
            for b in tans:
                n = np.array([a, b, 1.0]) / math.sqrt(a * a + b * b + 1.0)
                hist = np.convolve(np.histogram(S @ n, bins=bins)[0], np.ones(3), "same")
                if hist.max() > best[0]:
                    best = (int(hist.max()), n, -float(bins[int(hist.argmax())] + 0.005))
    if best[0] < 50:
        raise FloorError("no level plane in %d points%s" % (
            len(S), "" if expect is None else " within 10 cm of %.3f m below the sensor" % expect))
    n, d = refine(S, best[1], best[2], tol)

    hist, edges = np.histogram(S @ n + d, bins=np.arange(-reach, reach + 1e-9, 0.01))
    hist = np.convolve(hist, np.ones(3), "same")
    # A far floor is thin: the upper floor past the ramps holds 15 % of the near floor's
    # peak in the self-test. With expect a peak that small may be the floor; without it
    # the lowest peak wins, so a thin one below the floor must not count.
    share = 0.3 if expect is None else 0.1
    peaks = []                                   # tallest first, at least 4 cm apart
    for i in np.argsort(hist)[::-1]:
        if hist[i] < share * hist.max():
            break
        if all(abs(i - j) >= 4 for j in peaks):
            peaks.append(int(i))
    at = {i: float(edges[i] + 0.005) for i in peaks}    # height of a peak above the plane found
    pick = min(peaks) if expect is None else min(peaks, key=lambda i: abs(d - at[i] - expect))
    n, d = refine(S, n, d - at[pick], tol)
    # Last pass on the floor's own ground. A wide upper floor 65 mm up still drops one
    # point in ten inside tol at 8 m and tips the plane toward itself: the upper floor read
    # 6 mm low in the self-test. So: only the 20 cm columns whose mean height is the floor's.
    h = S @ n + d
    ij = np.floor(S[:, :2] / 0.20).astype(np.int64)
    ij -= ij.min(0)
    key = ij[:, 0] * (int(ij[:, 1].max()) + 1) + ij[:, 1]
    near = np.abs(h) < 0.10
    cnt = np.bincount(key[near], minlength=int(key.max()) + 1)
    mean = np.bincount(key[near], weights=h[near], minlength=len(cnt)) / np.maximum(cnt, 1)
    own = near & (cnt[key] >= 5) & (np.abs(mean[key]) < 0.015)
    if (own & (np.abs(h) < tol)).sum() >= 0.5 * (np.abs(h) < tol).sum():   # not in a cluttered room: too few points per column
        n, d = refine(S[own], n, d, tol)
    if expect is not None and abs(d - expect) > 0.03:
        raise FloorError(
            "no floor %.3f m below the sensor: the nearest level plane is %.3f m below it. If that plane "
            "is the floor the robot stands on, give its distance as --height (check with a tape measure). "
            "If not, the floor is out of view: the lowest beam is 7 deg down and meets a floor %.2f m "
            "below it only %.1f m away, so park with more open floor around."
            % (expect, d, expect, expect / math.tan(math.radians(7.0))))
    return n, d


def level(P, n, about=(0.0, 0.0, 0.0)):
    """P turned by the smallest rotation that takes n to +z, about a point. Keeps heading."""
    v = np.cross(n, [0.0, 0.0, 1.0])
    s, c = np.linalg.norm(v), n[2]
    if s < 1e-12:
        return P.copy()
    k = v / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = (np.eye(3) + s * K + (1 - c) * (K @ K)).astype(P.dtype)
    about = np.asarray(about, P.dtype)
    return (P - about) @ R.T + about


# --- 5 cm lattice in the base grid's frame -------------------------------------
def grid_stats(xy, h, origin):
    """A patch of the 5 cm lattice anchored at the base grid's origin: per cell the median
    height and the count of the points in FLOOR_BAND, and the count of the points in TALL.
    Rows are y, columns are x. Offset and size are even, so 2x2 blocks are base cells."""
    ij = np.floor((xy - np.asarray(origin)) / RES).astype(np.int64)
    lo = ij.min(0)
    lo -= lo % 2
    size = ij.max(0) + 1 - lo
    size += size % 2
    shape = (int(size[1]), int(size[0]))
    flat = (ij[:, 1] - lo[1]) * shape[1] + (ij[:, 0] - lo[0])
    low = h < FLOOR_BAND[1]
    tall = np.bincount(flat[~low], minlength=shape[0] * shape[1]).reshape(shape)
    f, z = flat[low], h[low]
    order = np.lexsort((z, f))
    f, z = f[order], z[order]
    med = np.full(shape[0] * shape[1], np.nan)
    cnt = np.zeros(shape[0] * shape[1], np.int64)
    if len(f):
        start = np.r_[0, np.nonzero(np.diff(f))[0] + 1]
        n = np.diff(np.r_[start, len(f)])
        med[f[start]] = z[start + (n - 1) // 2]
        cnt[f[start]] = n
    return dict(med=med.reshape(shape), cnt=cnt.reshape(shape), tall=tall, i0=int(lo[0]), j0=int(lo[1]))


def merge(patches):
    """One patch from several scans: counts add, heights average by count."""
    i0 = min(p["i0"] for p in patches)
    j0 = min(p["j0"] for p in patches)
    i1 = max(p["i0"] + p["cnt"].shape[1] for p in patches)
    j1 = max(p["j0"] + p["cnt"].shape[0] for p in patches)
    num = np.zeros((j1 - j0, i1 - i0))
    cnt = np.zeros(num.shape, np.int64)
    tall = np.zeros(num.shape, np.int64)
    for p in patches:
        s = (slice(p["j0"] - j0, p["j0"] - j0 + p["cnt"].shape[0]),
             slice(p["i0"] - i0, p["i0"] - i0 + p["cnt"].shape[1]))
        num[s] += np.where(p["cnt"] > 0, p["med"], 0.0) * p["cnt"]
        cnt[s] += p["cnt"]
        tall[s] += p["tall"]
    med = np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan)
    return dict(med=med, cnt=cnt, tall=tall, i0=i0, j0=j0)


def elevation(patch):
    """(Z, obst): floor height per cell, nan where not seen, and the obstacle mask.

    A cell's height is the count-weighted mean of the cell medians in its 3x3 block:
    one point is good to about 2 cm at these ranges and a far cell holds only a few. A
    cell whose block has under MIN_PTS points looks in 5x5 and then 7x7, and stays
    unknown after that."""
    obst = patch["tall"] >= MIN_TALL
    w = np.where(obst | (patch["cnt"] == 0), 0.0, np.minimum(patch["cnt"], 10.0))
    zw = np.where(w > 0, patch["med"], 0.0) * w
    Z = np.full(w.shape, np.nan)
    for k in (3, 5, 7):
        den = uniform_filter(w, k, mode="constant") * k * k
        num = uniform_filter(zw, k, mode="constant") * k * k
        ok = np.isnan(Z) & (den >= MIN_PTS - 1e-6)
        Z[ok] = num[ok] / den[ok]
    Z[obst] = np.nan
    return Z, obst


def terrain_cost(Z, obst, p):
    """{"G": occ, "B50": occ} on the 5 cm lattice: 0..100, -1 where nothing was seen."""
    floor = np.isfinite(Z)
    if not floor.any():
        raise ValueError("no floor cell in the patch")
    # A cell without a floor height, unseen or under an obstacle, takes the nearest floor
    # height, so it adds no step of its own. An obstacle is lethal on its own cells and
    # Nav2's inflation keeps the robot off it, as with any map. Until 7 Dec 2026 an obstacle
    # was a 2 m step in the elevation (g.WALL_H, as the sim's walls are): the 5x5 slope
    # filter then vetoed 0.15 m of floor around it, and in F4's 2 m opening between the
    # barriers that left the planner a free strip 0.4 m wide on the seam of the two ramps.
    idx = distance_transform_edt(~floor, return_distances=False, return_indices=True)
    slope, step, rough, grade = g.terrain_layers(Z[tuple(idx)])
    known = floor | obst
    out = {}
    for name, mode, thr in CONDITIONS:
        q = copy.copy(p)
        if thr is not None:
            q.tc_thresh = thr
        occ = np.where(obst, 100, g.occupancy(mode, slope, step, rough, grade, q))
        out[name] = np.where(known, occ, -1).astype(np.int16)
    return out


def pool2(a):
    """Max over 2x2 blocks: 5 cm to the base grid's 0.1 m. Unknown only if all four are."""
    h, w = a.shape
    return a.reshape(h // 2, 2, w // 2, 2).max(axis=(1, 3))


def nav_grid(occ):
    """(grid, unseen): occupancy on the 0.1 m grid for Nav2 and the count of its cells that
    nothing was seen in. Those are free, as in the robot's own 2D map (free unless a
    point says obstacle): the floor nearer than 5 m to a dwell is never seen, and an
    unknown cell costs NavFn five times a free one, which would bend every plan around
    the place the robot stood."""
    coarse = pool2(occ)
    return np.maximum(coarse, 0), int((coarse < 0).sum())


# --- map_server files -----------------------------------------------------------
def read_base_meta(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        y = yaml.safe_load(f)
    if abs(float(y["resolution"]) - 2 * RES) > 1e-9:
        # ponytail: only a 0.1 m base grid, like the robot's own 2D map. Other
        # resolutions need pool2 generalised.
        sys.exit("%s: resolution %s, need %.2f" % (path, y["resolution"], 2 * RES))
    return y, (float(y["origin"][0]), float(y["origin"][1]))


def read_base(path):
    """(occ, origin): the base grid as map_server reads it, row 0 at the lowest y."""
    y, origin = read_base_meta(path)
    img = y["image"] if os.path.isabs(y["image"]) else os.path.join(os.path.dirname(os.path.abspath(path)), y["image"])
    with open(img, "rb") as f:
        if f.readline().strip() != b"P5":
            sys.exit("%s: not a binary PGM" % img)
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()
        w, h = map(int, line.split())
        if int(f.readline()) != 255:
            sys.exit("%s: need maxval 255" % img)
        pix = np.frombuffer(f.read(w * h), np.uint8).reshape(h, w)[::-1].astype(np.int16)
    if y.get("mode", "trinary") == "raw":
        occ = np.where(pix <= 100, pix, -1)
    else:
        o = pix / 255.0 if y.get("negate", 0) else 1.0 - pix / 255.0
        occ = np.where(o > y["occupied_thresh"], 100, np.where(o < y["free_thresh"], 0, -1))
    return occ.astype(np.int16), origin


def write_map(folder, name, occ, origin):
    """PGM in map_server's raw mode: a pixel is the occupancy 0..100, 255 is unknown."""
    os.makedirs(folder, exist_ok=True)
    h, w = occ.shape
    with open(os.path.join(folder, name + ".pgm"), "wb") as f:
        f.write(b"P5\n%d %d\n255\n" % (w, h))
        f.write(np.where(occ < 0, 255, occ).astype(np.uint8)[::-1].tobytes())
    path = os.path.join(folder, name + ".yaml")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("image: %s.pgm\nmode: raw\nresolution: %.2f\norigin: [%.3f, %.3f, 0.0]\n"
                "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n" % (name, 2 * RES, origin[0], origin[1]))
    return path


def save_patch(path, patch, origin, meta):
    np.savez_compressed(path, med=patch["med"], cnt=patch["cnt"], tall=patch["tall"],
                        i0=patch["i0"], j0=patch["j0"], origin=np.asarray(origin), meta=json.dumps(meta))


def load_patch(path):
    with np.load(path) as z:
        return (dict(med=z["med"], cnt=z["cnt"], tall=z["tall"], i0=int(z["i0"]), j0=int(z["j0"])),
                tuple(float(v) for v in z["origin"]), json.loads(str(z["meta"])))


# --- sources -------------------------------------------------------------------
def scan_to_patch(P, pose, lidar, height, origin):
    """Patch from points in the LiDAR frame, taken with the robot at pose (x, y, yaw) in
    the map and the LiDAR at (x, y, yaw) in base_link, height m above the floor the robot
    stands on. Returns (patch, meta)."""
    n, d = fit_floor(P[P[:, 2] < 0.0], expect=height)
    h = P @ n + d
    meta = dict(points=int(len(P)), lidar_height_m=round(d, 4), mount_height_m=round(height, 4),
                tilt_deg=round(math.degrees(math.acos(min(1.0, n[2]))), 3),
                floor_share=round(float((np.abs(h) < 0.03).mean()), 3))
    keep = (h >= FLOOR_BAND[0]) & (h < TALL[1])
    P, h = P[keep], h[keep]
    xy = level(P, n)[:, :2]
    for x, y, yaw in (lidar, pose):                 # LiDAR -> base_link -> map
        c, s = math.cos(yaw), math.sin(yaw)
        xy = np.c_[c * xy[:, 0] - s * xy[:, 1] + x, s * xy[:, 0] + c * xy[:, 1] + y]
    return grid_stats(xy, h, origin), meta


def bag_messages(bag, topics):
    """(topic, type name, message, ns) of a bag's topics. rosbag2_py where ROS is installed; on a
    PC without ROS the mcap package (pip install mcap mcap-ros2-support), so that a bag copied
    off the robot is read away from the robot's only computer."""
    try:
        import rosbag2_py
    except ImportError:
        import glob
        from mcap_ros2.reader import read_ros2_messages
        for f in sorted(glob.glob(os.path.join(bag, "*.mcap"))) or [bag]:
            for m in read_ros2_messages(f, topics=topics):
                yield m.channel.topic, m.schema.name, m.ros_msg, m.log_time_ns
        return
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    r.set_filter(rosbag2_py.StorageFilter(topics=topics))
    while r.has_next():
        topic, data, t = r.read_next()
        yield topic, types[topic], deserialize_message(data, get_message(types[topic])), t


def read_scan(bag, start, dur, rmax):
    """Points (LiDAR frame), poses, static transforms and top speed of a bag window."""
    clouds, poses, lio, tf, vmax, first, frame = [], [], [], {}, 0.0, None, None
    yaw_of = lambda q: math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    for topic, kind, m, t in bag_messages(
            bag, ["/livox/lidar", "/odom", POSE_TOPIC, "/Odometry", "/tf_static"]):
        first = t if first is None else first
        s = (t - first) * 1e-9
        if topic == "/tf_static":
            for x in m.transforms:
                tf[(x.header.frame_id, x.child_frame_id)] = (
                    x.transform.translation.x, x.transform.translation.y,
                    yaw_of(x.transform.rotation), x.transform.translation.z)
            continue
        if s < start:
            continue
        if s > start + dur:
            break
        if topic == "/livox/lidar":
            # the Livox driver sends CustomMsg or PointCloud2 on /livox/lidar, depending on how it is launched
            if kind.endswith("CustomMsg"):
                Q = np.array([(p.x, p.y, p.z) for p in m.points], dtype=np.float32).reshape(-1, 3)
            else:
                off = {f.name: f.offset for f in m.fields}
                dt = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3,
                               "offsets": [off["x"], off["y"], off["z"]], "itemsize": m.point_step})
                a = np.frombuffer(m.data, dtype=dt, count=m.width * m.height)
                Q = np.stack([a["x"], a["y"], a["z"]], axis=1)
            r2 = (Q * Q).sum(1)
            # 0,0,0 is "no return"; above 1.6 m over the sensor is ceiling, past TALL at any tilt
            clouds.append(Q[(r2 > 0.25) & (r2 < rmax * rmax) & (Q[:, 2] < 1.6)])
            frame = m.header.frame_id
        elif topic == "/odom":
            vmax = max(vmax, abs(m.twist.twist.linear.x), abs(m.twist.twist.angular.z))
        elif topic == "/Odometry":                  # FAST-LIO: the sensor in the map it is building
            lio.append((m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m.pose.pose.orientation)))
        else:
            poses.append((m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m.pose.pose.orientation)))
    if not clouds:
        sys.exit("%s: no /livox/lidar between %.0f and %.0f s" % (bag, start, start + dur))
    return np.concatenate(clouds), np.array(poses), np.array(lio), tf, vmax, frame


def cmd_scan(a):
    _, origin = read_base_meta(a.base)
    P, poses, lio, tf, vmax, frame = read_scan(a.bag, a.start, a.dur, a.rmax)
    if vmax > 0.005:
        sys.exit("the robot moved in this window (odom up to %.3f m/s or rad/s): pick a window where it "
                 "stands still" % vmax)
    mid = lambda p: (float(np.median(p[:, 0])), float(np.median(p[:, 1])),
                     math.atan2(np.sin(p[:, 2]).mean(), np.cos(p[:, 2]).mean()))
    from_lio = False
    if a.pose:
        pose = (a.pose[0], a.pose[1], math.radians(a.pose[2]))
    elif len(poses):
        pose = mid(poses)
    elif len(lio):
        # Bag recorded while FAST-LIO was mapping: /Odometry is the sensor pose in that run's map,
        # so it is only right with the map saved from the same run, and no mount is applied.
        # ponytail: the IMU-to-LiDAR offset (a few cm inside the MID-360) is ignored; read it from
        # the FAST-LIO config if a 5 cm cell ever matters.
        pose, from_lio = mid(lio), True
        moved = float(np.abs(lio[:, :2] - np.median(lio[:, :2], 0)).max())
        if moved > 0.02:                            # a bag without /odom has no speed to check
            sys.exit("the robot moved in this window (/Odometry spread %.3f m): pick a window where it "
                     "stands still" % moved)
    else:
        sys.exit("no %s or /Odometry in the window: give --pose X Y YAW_DEG" % POSE_TOPIC)
    mount = tf.get(("base_link", frame))
    if a.lidar:
        lidar = (a.lidar[0], a.lidar[1], math.radians(a.lidar[2]))
    elif from_lio:
        lidar = (0.0, 0.0, 0.0)
    elif mount:
        lidar = mount[:3]
    else:
        sys.exit("no base_link -> %s in /tf_static: give --lidar X Y YAW_DEG" % frame)
    if a.height:
        height = a.height
    elif mount:
        # the TF tree's answer if base_link is on the floor. On Steve it is not: the tree
        # says 0.572 m and the floor is about 0.715 m down (tape, 4 Dec 2026), so give --height
        height = mount[3] + tf.get(("base_footprint", "base_link"), (0, 0, 0, 0.0))[3]
    else:
        sys.exit("no base_link -> %s in /tf_static: give --height M" % frame)
    patch, meta = scan_to_patch(P, pose, lidar, height, origin)
    meta.update(source=os.path.basename(os.path.normpath(a.bag)), start_s=a.start, dur_s=a.dur,
                pose=[round(v, 4) for v in pose], lidar=[round(v, 4) for v in lidar], odom_vmax=round(vmax, 5))
    save_patch(a.out, patch, origin, meta)
    print(json.dumps(meta))
    print("wrote", a.out, patch["cnt"].shape)


def survey_heights(X, Y, s):
    """Floor height at map points (X, Y) from a hand survey s: 0 on the lower floor,
    step.rise_m past the step line, and on each ramp the height above its foot.

    A line is two map points [a, b] given left to right as seen from the lower floor, so
    uphill is to the left of a -> b. A ramp is its foot line, the taped length of its
    surface, and the angle measured on the side edge at a and at b; between the edges the
    rise is interpolated, which is how a twisted board lies."""
    def frame(line):                                # (along a -> b, uphill of it, |ab|)
        a, b = np.asarray(line, float)
        w = float(np.linalg.norm(b - a))
        u = (b - a) / w
        return (X - a[0]) * u[0] + (Y - a[1]) * u[1], (Y - a[1]) * u[0] - (X - a[0]) * u[1], w

    Z = np.where(frame(s["step"]["line"])[1] >= 0, float(s["step"]["rise_m"]), 0.0)
    for r in s["ramps"]:
        along, up, w = frame(r["foot"])
        sa, sb = (math.sin(math.radians(v)) for v in r["angle_deg"])
        run = r["length_m"] * math.cos(math.radians(sum(r["angle_deg"]) / 2))
        on = (along >= 0) & (along <= w) & (up >= 0) & (up <= run)
        Z = np.where(on, up / run * r["length_m"] * (sa + (sb - sa) * along / w), Z)
    return Z


def cmd_survey(a):
    """A scan's patch with the floor heights inside the survey's box taken from the survey
    (survey_heights). The obstacle counts stay the scan's: barriers and walls. JSON:
    {"box": [X0, X1, Y0, Y1], "step": {"line": [[x, y], [x, y]], "rise_m": H},
     "ramps": [{"name": ..., "foot": [[x, y], [x, y]], "length_m": L, "angle_deg": [A, B]}]}"""
    patch, origin, meta = load_patch(a.scan)
    with open(a.ramps, encoding="utf-8") as f:
        s = json.load(f)
    xc = origin[0] + (patch["i0"] + np.arange(patch["cnt"].shape[1]) + 0.5) * RES
    yc = origin[1] + (patch["j0"] + np.arange(patch["cnt"].shape[0]) + 0.5) * RES
    X, Y = np.meshgrid(xc, yc)
    for r in s["ramps"]:
        # the ramp's top must meet the edge of the upper floor: a foot line or a length that is
        # off by more than one cell would leave a strip of floor, or a wall, between them
        a_, b_ = np.asarray(r["foot"], float)
        n = np.array([-(b_ - a_)[1], (b_ - a_)[0]]) / np.linalg.norm(b_ - a_)
        run = r["length_m"] * math.cos(math.radians(sum(r["angle_deg"]) / 2))
        sa, sb = np.asarray(s["step"]["line"], float)
        ns = np.array([-(sb - sa)[1], (sb - sa)[0]]) / np.linalg.norm(sb - sa)
        gap = [float((p + run * n - sa) @ ns) for p in (a_, b_)]
        print("%s: top to the step line %+.0f and %+.0f mm, rise at the top %.0f and %.0f mm (step %.0f)"
              % (r.get("name", "ramp"), gap[0] * 1000, gap[1] * 1000,
                 *(r["length_m"] * math.sin(math.radians(v)) * 1000 for v in r["angle_deg"]), s["step"]["rise_m"] * 1000))
        if max(abs(v) for v in gap) > RES:
            sys.exit("%s: its top is more than %.0f mm from the step line" % (r.get("name", "ramp"), RES * 1000))
    x0, x1, y0, y1 = s["box"]
    box = (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)
    if not box.any():
        sys.exit("the survey's box lies outside the scan's patch")
    patch["med"] = np.where(box, survey_heights(X, Y, s), patch["med"])
    patch["cnt"] = np.where(box, 10, patch["cnt"])  # full weight in elevation()
    meta.update(survey=os.path.basename(a.ramps), survey_cells=int(box.sum()))
    save_patch(a.out, patch, origin, meta)
    print(json.dumps(meta))
    print("wrote", a.out, "%d cells of 5 cm from the survey" % int(box.sum()))


def cmd_pcd(a):
    """Elevation from a saved map. For checking the plumbing: see the module docstring
    for why a saved FAST-LIO map is not good enough for a 65 mm ramp."""
    from pcd_slope import load_pcd
    _, origin = read_base_meta(a.base)
    P = load_pcd(a.pcd)
    x0, x1, y0, y1 = a.roi
    P = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)]
    n, d = fit_floor(P[P[:, 2] < np.percentile(P[:, 2], 5) + 0.6])
    h = P @ n + d
    meta = dict(source=os.path.basename(a.pcd), roi=a.roi, points=int(len(P)),
                tilt_deg=round(math.degrees(math.acos(min(1.0, n[2]))), 3),
                floor_share=round(float((np.abs(h) < 0.03).mean()), 3))
    keep = (h >= FLOOR_BAND[0]) & (h < TALL[1])
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.0])
    c[2] = -(n[0] * c[0] + n[1] * c[1] + d) / n[2]
    patch = grid_stats(level(P[keep], n, c)[:, :2], h[keep], origin)
    save_patch(a.out, patch, origin, meta)
    print(json.dumps(meta))
    print("wrote", a.out, patch["cnt"].shape)


def cmd_base(a):
    """The Nav2 grid of a saved map again, on the same lattice, with heights taken from the
    floor plane fitted in --level. A grid whose obstacle band is taken in map z, from an
    assumed floor height, can hold the floor itself inside the band: a floor seen densely
    comes out occupied, and so does any floor of a map that is not level. F4_ramp_20261207 is 0.95 deg off level along the corridor and its floor
    was scanned from a standstill: the corridor came out as one obstacle."""
    from pcd_slope import load_pcd
    old, origin = read_base(a.base)
    P = load_pcd(a.pcd)
    x0, x1, y0, y1 = a.level
    B = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)]
    n, d = fit_floor(B[B[:, 2] < np.percentile(B[:, 2], 5) + 0.6])
    h = P @ n + d
    H, W = old.shape

    def count(m):                                   # points per 0.1 m cell of the base lattice
        i = np.floor((P[m, 0] - origin[0]) / (2 * RES)).astype(int)
        j = np.floor((P[m, 1] - origin[1]) / (2 * RES)).astype(int)
        ok = (i >= 0) & (i < W) & (j >= 0) & (j < H)
        c = np.zeros((H, W), np.int32)
        np.add.at(c, (j[ok], i[ok]), 1)
        return c

    occ = count((h >= a.band[0]) & (h < a.band[1])) >= 2    # two points or more
    cleared = 0
    for bx0, bx1, by0, by1 in a.clear or ():
        # People who stood still while the map was recorded. Every cell of a box goes, so a box
        # must stop short of the walls. Keeping the cells with points above the band does not
        # work in F4: the ceiling is above every cell and the corridor's parapet is 1 m high.
        i0, i1 = (int(math.floor((v - origin[0]) / (2 * RES))) for v in (bx0, bx1))
        j0, j1 = (int(math.floor((v - origin[1]) / (2 * RES))) for v in (by0, by1))
        box = np.zeros((H, W), bool)
        box[max(j0, 0):j1 + 1, max(i0, 0):i1 + 1] = True
        cleared += int((occ & box).sum())
        occ &= ~box
    with open(a.out, "wb") as f:                    # trinary: 0 occupied, 254 free
        f.write(b"P5\n%d %d\n255\n" % (W, H))
        f.write(np.where(occ, 0, 254).astype(np.uint8)[::-1].tobytes())
    print("floor plane in the box: %.2f deg off level, %d points of the box within 3 cm of it"
          % (math.degrees(math.acos(min(1.0, n[2]))), int((np.abs(B @ n + d) < 0.03).sum())))
    print("occupied 0.1 m cells: %d before, %d now (%d dropped, %d new, %d of the dropped by --clear) -> %s"
          % (int((old == 100).sum()), int(occ.sum()), int(((old == 100) & ~occ).sum()),
             int(((old != 100) & occ).sum()), cleared, a.out))


def cmd_cost(a):
    base, origin = read_base(a.base)
    patches = []
    for path in a.elev:
        patch, org, meta = load_patch(path)
        if np.abs(np.subtract(org, origin)).max() > 1e-6:
            sys.exit("%s was gridded for another base grid (origin %s, not %s)" % (path, org, origin))
        patches.append(patch)
        print(path, json.dumps(meta))
    patch = merge(patches)
    Z, obst = elevation(patch)
    p = g.Params.from_fit(a.limit)
    print("theta_max %.2f deg, C_rr %.4f from %s" % (math.degrees(p.slope_max), p.c_rr, a.limit))
    occ = terrain_cost(Z, obst, p)
    flat = Z[np.isfinite(Z) & (np.abs(Z) < 0.03)]
    print("5 cm cells: %d seen of %d (%.0f %%), %d obstacle; floor cells within 3 cm of zero: sd %.1f mm"
          % (int((np.isfinite(Z) | obst).sum()), Z.size, (np.isfinite(Z) | obst).mean() * 100,
             int(obst.sum()), flat.std() * 1000 if len(flat) else float("nan")))
    br, bc = patch["j0"] // 2, patch["i0"] // 2
    for name, _, _ in CONDITIONS:
        coarse, unseen = nav_grid(occ[name])
        out = np.full(base.shape, -1, np.int16) if a.patch_only else base.copy()
        r0, c0 = max(br, 0), max(bc, 0)
        r1, c1 = min(br + coarse.shape[0], base.shape[0]), min(bc + coarse.shape[1], base.shape[1])
        if r1 <= r0 or c1 <= c0:
            sys.exit("the scans lie outside the base grid")
        # Inside the scanned box a cell is what the scans saw. A cell they saw nothing in is
        # free, unless the base grid has an obstacle there: a wall behind a barrier, or further
        # away than --rmax, is still a wall. Until 7 Dec 2026 those cells were free as well.
        sub = (slice(r0 - br, r1 - br), slice(c0 - bc, c1 - bc))
        kept = (pool2(occ[name])[sub] < 0) & (out[r0:r1, c0:c1] >= 100)
        out[r0:r1, c0:c1] = np.where(kept, 100, coarse[sub])
        print("%-3s 0.1 m cells in the scanned box: free %d (%d of them unseen), priced 1..99 %d, lethal %d, "
              "and %d unseen cells keep the base grid's obstacle -> %s"
              % (name, int((coarse == 0).sum()) - int(kept.sum()), unseen - int(kept.sum()),
                 int(((coarse > 0) & (coarse < 100)).sum()), int((coarse >= 100).sum()), int(kept.sum()),
                 write_map(a.out, "cost_" + name, out, origin)))
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ext = [origin[0] + patch["i0"] * RES, origin[0] + (patch["i0"] + Z.shape[1]) * RES,
               origin[1] + patch["j0"] * RES, origin[1] + (patch["j0"] + Z.shape[0]) * RES]
        fig, ax = plt.subplots(1, 3, figsize=(24, 8))
        for x, img, kw, lab in [
                (ax[0], np.where(obst, np.nan, Z), dict(cmap="turbo", vmin=-0.03, vmax=0.12), "height above the floor (m)"),
                (ax[1], np.where(occ["G"] < 0, np.nan, occ["G"]), dict(cmap="RdYlGn_r", vmin=0, vmax=100), "G occupancy"),
                (ax[2], np.where(occ["B50"] < 0, np.nan, occ["B50"]), dict(cmap="RdYlGn_r", vmin=0, vmax=100), "B50 occupancy")]:
            fig.colorbar(x.imshow(img, origin="lower", extent=ext, interpolation="nearest", **kw), ax=x, label=lab, fraction=0.04)
            x.set_xlabel("map x (m)")
            x.set_ylabel("map y (m)")
            x.set_aspect("equal")
            x.grid(True, lw=0.3)
            if a.view:
                x.set_xlim(a.view[0], a.view[1])
                x.set_ylim(a.view[2], a.view[3])
        fig.tight_layout()
        fig.savefig(a.png, dpi=70)
        print("wrote", a.png)


def cmd_params(a):
    """Copy of a Nav2 params file whose global costmap keeps graded costs.

    trinary_costmap is read by the costmap, not by the static layer: under static_layer it
    is ignored and every cost of 1..99 becomes free (sim/README.md)."""
    import yaml
    with open(a.src, encoding="utf-8") as f:
        lines = f.read().split("\n")
    start = lines.index("global_costmap:")
    hits = [i for i in range(start, len(lines)) if lines[i].strip() == "track_unknown_space: true"]
    if len(hits) != 1:
        sys.exit("%s: expected one 'track_unknown_space: true' under global_costmap, found %d" % (a.src, len(hits)))
    pad = lines[hits[0]][:len(lines[hits[0]]) - len(lines[hits[0]].lstrip())]
    lines.insert(hits[0] + 1, pad + "trinary_costmap: false     # real_costmap.py: keep costs 1..99 of the map")
    text = "\n".join(lines)
    got = yaml.safe_load(text)["global_costmap"]["global_costmap"]["ros__parameters"]
    assert got["trinary_costmap"] is False and "trinary_costmap" not in got["static_layer"], got
    with open(a.dst, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("wrote", a.dst)


# --- self-test -------------------------------------------------------------------
def fake_scan(top=6.5, seconds=60, rng=None, gap=0.0):
    """A MID360 standing top m before the top of two 65 mm ramps, 12 deg on the left
    (y 0..1) and 1:12 on the right (y -1..0), in a 4 m wide corridor; from each ramp to
    the wall a 0.5 m barrier stands on the edge of the upper floor. With gap the ramps
    stand that far apart, a barrier between them. The sensor is as
    Steve's reads in the lab bag of 3 Dec 2026: 0.72 m above the floor and tilted 1.25
    deg, here toward the ramps with 0.25 deg of roll, so its lowest beam meets the floor
    5.0 m away. The pipeline is not told the tilt. Range noise 2 cm and angle noise 0.15
    deg, the 1-sigma values of the MID360 manual. Returns the points in the sensor frame
    and the layout."""
    rng = rng or np.random.default_rng(1)
    rise, hs, y0 = 0.065, 0.72, gap / 2
    xs, xg = top - rise / math.tan(math.radians(12.0)), top - rise * 12.0
    n = int(200000 * seconds * 12 / 59)            # the rays from -7 to +5 deg of its -7..52
    az = rng.uniform(-math.pi, math.pi, n)
    el = np.radians(rng.uniform(-7.0, 5.0, n))
    D = np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
    cr, sr, cp, sp = (math.cos(math.radians(0.25)), math.sin(math.radians(0.25)),
                      math.cos(math.radians(1.25)), math.sin(math.radians(1.25)))
    R = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    W = D @ R.T                                     # ray directions in the world
    t = np.full(n, np.inf)

    def hit(tt, ok):
        ok &= (tt > 0) & (tt < t)
        t[ok] = tt[ok]

    with np.errstate(divide="ignore", invalid="ignore"):
        for z0, slope, x0, x1, ya, yb in (
                (0.0, 0.0, -30.0, top, -2.0, 2.0),                             # lower floor
                (rise, 0.0, top, 30.0, -2.0, 2.0),                             # upper floor
                (0.0, math.tan(math.radians(12.0)), xs, top, y0, y0 + 1.0),    # 12 deg ramp
                (0.0, 1 / 12.0, xg, top, -y0 - 1.0, -y0)):                     # 1:12 ramp
            # the plane z = z0 + slope * (x - x0), seen from (0, 0, hs)
            tt = (z0 - slope * x0 - hs) / (W[:, 2] - slope * W[:, 0])
            X, Y = tt * W[:, 0], tt * W[:, 1]
            ok = (X >= x0) & (X < x1) & (Y >= ya) & (Y < yb)
            if not slope and z0 == 0.0:             # the floor stops where a ramp starts
                ok &= ~((Y >= y0) & (Y < y0 + 1) & (X >= xs)) & ~((Y >= -y0 - 1) & (Y < -y0) & (X >= xg))
            hit(tt, ok)
        tt = top / W[:, 0]                          # a 0.5 m barrier closes the 65 mm edge beside the ramps
        Y, Z = tt * W[:, 1], hs + tt * W[:, 2]
        hit(tt, (np.abs(Y) < 2) & ((np.abs(Y) >= y0 + 1) | (np.abs(Y) < y0)) & (Z >= 0) & (Z < 0.5))
        for wall in (-2.0, 2.0):
            tt = wall / W[:, 1]
            Z = hs + tt * W[:, 2]
            hit(tt, (Z >= 0) & (Z < 2.5))
    ok = np.isfinite(t) & (t < 12.0)
    t, D = t[ok], D[ok]
    D = D + rng.normal(0, math.radians(0.15), D.shape)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    return D * (t + rng.normal(0, 0.02, len(t)))[:, None], (xs, xg, top, rise, hs)


def selftest(out=None):
    import tempfile
    P, (xs, xg, top, rise, hs) = fake_scan()
    origin = (-10.03, -6.01)
    # a table top 8 cm below the sensor with five times the floor's points, as in the lab
    # bag of 3 Dec 2026: the floor must still be the plane the robot stands on
    rng = np.random.default_rng(2)
    table = np.c_[rng.uniform(1.0, 4.0, 900000), rng.uniform(-1.5, 1.5, 900000), rng.normal(-0.08, 0.01, 900000)]
    _, d = fit_floor(np.r_[P[P[:, 2] < 0.0], table], expect=hs)
    assert abs(d - hs) < 0.01, d
    try:                                            # and a height that fits no floor is refused
        fit_floor(P[P[:, 2] < 0.0], expect=hs + 0.15)
        raise AssertionError("a floor 15 cm from the given height was accepted")
    except FloorError:
        pass
    # Two dwells, the second 3.5 m further from the ramps: the floor a dwell cannot see
    # (nearer than 5 m) comes from the other one. The height given is 2 cm off, as a
    # tape measure may be.
    patches = []
    for back in (0.0, 3.5):
        Q = P if not back else fake_scan(top + back, rng=np.random.default_rng(3))[0]
        patch, meta = scan_to_patch(Q, (-back, 0.0, 0.0), (0.0, 0.0, 0.0), hs + 0.02, origin)
        print("selftest scan:", json.dumps(meta))
        assert abs(meta["lidar_height_m"] - hs) < 0.01, meta    # the lower floor, not the upper one
        assert abs(meta["tilt_deg"] - 1.27) < 0.2, meta         # 0.25 deg roll with 1.25 deg pitch
        patches.append(patch)
    patch = merge(patches)
    Z, obst = elevation(patch)
    p = g.Params()
    p.slope_max, p.c_rr = math.radians(23.46), 0.0694           # Steve, limit.json of 3 Dec 2026
    occ = terrain_cost(Z, obst, p)
    xc = origin[0] + (patch["i0"] + np.arange(Z.shape[1]) + 0.5) * RES
    yc = origin[1] + (patch["j0"] + np.arange(Z.shape[0]) + 0.5) * RES
    X, Y = np.meshgrid(xc, yc)

    def box(x0, x1, y0, y1):
        return (X > x0) & (X < x1) & (Y > y0) & (Y < y1)

    up = Z[box(top + 0.3, top + 1.5, -0.9, 0.9)]                # past the ramps; the barriers shadow the rest
    print("selftest: upper floor reads %.1f mm (true %.0f)" % (np.nanmedian(up) * 1000, rise * 1000))
    assert np.isfinite(up).mean() > 0.9 and abs(np.nanmedian(up) - rise) < 0.005, (np.isfinite(up).mean(), np.nanmedian(up))
    floor = box(2.0, xg - 0.4, -1.6, 1.6)
    sd = np.nanstd(Z[floor])
    assert np.isfinite(Z[floor]).mean() > 0.95 and sd < 0.006, (np.isfinite(Z[floor]).mean(), sd)
    want = int(g.graded_occ(0.0, math.radians(12.0), 0.0, p))   # 40 with Steve's limits
    steep = occ["G"][box(xs + 0.05, top - 0.05, 0.3, 0.7)]
    gentle = occ["G"][box(xg + 0.2, top - 0.2, -0.7, -0.3)]
    print("selftest: floor sd %.1f mm, G on the 12 deg ramp max %d (exact %d), on the 1:12 ramp max %d, "
          "floor cells priced %.1f %%" % (sd * 1000, steep.max(), want, gentle.max(), (occ["G"][floor] > 0).mean() * 100))
    assert abs(int(steep.max()) - want) <= 12, (steep.max(), want)
    assert gentle.max() <= 12, gentle.max()
    assert (occ["G"][floor] >= 100).sum() == 0 and (occ["G"][floor] > 0).mean() < 0.02
    assert (occ["B50"][box(xs + 0.05, top - 0.05, 0.3, 0.7)] == 0).all()   # B50 lets the 12 deg ramp through
    assert (occ["G"][box(4.0, 8.0, 1.95, 2.05)] == 100).all()              # the wall
    for name in occ:                                                       # the barriers, in both conditions
        for y0, y1 in ((-1.7, -1.2), (1.2, 1.7)):
            assert (occ[name][box(top - 0.03, top + 0.03, y0, y1)] == 100).all(), name

    # the plans: Nav2 settings of Steve, as platform_layout.py
    g.ROBOT_R, g.INFLATION_R, g.COST_SCALE = 0.25, 0.40, 2.5

    def rc(x, y):
        return int((y - origin[1]) / RES) - patch["j0"], int((x - origin[0]) / RES) - patch["i0"]

    # A 65 mm ramp is 0.31 m long at 12 deg, so its price buys only a short detour. The
    # check is the price itself: plan straight up each lane and compare.
    extra = {}
    for name in ("B50", "G"):
        cm = g.inflate(g.occ_to_cost(np.maximum(occ[name], 0).astype(np.int64)))
        steep_lane, gentle_lane = (g.plan(cm, rc(2.5, y), rc(top + 1.5, y))[1] for y in (0.5, -0.5))
        extra[name] = steep_lane - gentle_lane
    print("selftest: the 12 deg lane costs %.0f more than the 1:12 lane under G (%.2f m of free floor), "
          "%.0f under B50" % (extra["G"], extra["G"] / g.NEUTRAL_COST * RES, extra["B50"]))
    # under B50 the lanes differ only by how the barriers fall on the cells: under one free cell
    assert abs(extra["B50"]) <= g.NEUTRAL_COST and 150 <= extra["G"] - extra["B50"] <= 450, extra

    # survey: floor, a 4 deg ramp at mid-run, floor beside the ramp, upper floor past the step
    sv = dict(step=dict(line=[[2.0, 1.0], [2.0, -1.0]], rise_m=0.069),
              ramps=[dict(foot=[[1.0, 1.0], [1.0, 0.0]], length_m=1.0 / math.cos(math.radians(4.0)), angle_deg=[4.0, 4.0])])
    Zs = survey_heights(np.array([0.5, 1.5, 1.5, 2.5]), np.array([0.5, 0.5, -0.5, 0.5]), sv)
    assert np.allclose(Zs, [0.0, 0.5 * math.tan(math.radians(4.0)), 0.0, 0.069]), Zs

    # files: what map_server would read back is what was written
    coarse = pool2(occ["G"])
    with tempfile.TemporaryDirectory() as d:
        back, org = read_base(write_map(d, "cost_G", coarse, origin))
        assert (back == coarse).all() and org == origin, org
    if out:                                         # the scene as grids, for real_plan_check.py
        corner = (origin[0] + patch["i0"] * RES, origin[1] + patch["j0"] * RES)
        for name in occ:
            print("wrote", write_map(out, "cost_" + name, nav_grid(occ[name])[0], corner))
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="elevation patch from a bag recorded while the robot stands still")
    s.add_argument("bag")
    s.add_argument("--base", required=True, help="the map's Nav2 grid yaml: its origin anchors the lattice")
    s.add_argument("--start", type=float, default=0.0, help="s from the bag's first message")
    s.add_argument("--dur", type=float, default=60.0)
    s.add_argument("--rmax", type=float, default=12.0, help="m, drop returns further than this")
    s.add_argument("--pose", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"), help="robot in the map, if not on POSE_TOPIC")
    s.add_argument("--lidar", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"), help="LiDAR in base_link, if not /tf_static")
    s.add_argument("--height", type=float, help="LiDAR above the floor the robot stands on, m (tape measure); "
                   "default: z of base_link -> LiDAR in /tf_static")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_scan)
    s = sub.add_parser("survey", help="a scan's patch with the floor heights of a box taken from a hand survey")
    s.add_argument("scan")
    s.add_argument("--ramps", required=True, help="JSON: box, step line, ramps (see cmd_survey)")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_survey)
    s = sub.add_parser("pcd", help="elevation patch from a saved map (plumbing check)")
    s.add_argument("pcd")
    s.add_argument("--base", required=True)
    s.add_argument("--roi", type=float, nargs=4, required=True, metavar=("X0", "X1", "Y0", "Y1"))
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_pcd)
    s = sub.add_parser("base", help="a saved map's Nav2 grid again, heights taken from the fitted floor plane")
    s.add_argument("pcd")
    s.add_argument("--base", required=True, help="the robot's 2D map grid: its lattice is kept")
    s.add_argument("--level", type=float, nargs=4, required=True, metavar=("X0", "X1", "Y0", "Y1"),
                   help="box of open floor the plane is fitted in")
    s.add_argument("--band", type=float, nargs=2, default=(0.15, 1.8), metavar=("LO", "HI"),
                   help="m above the floor that is an obstacle")
    s.add_argument("--clear", type=float, nargs=4, action="append", metavar=("X0", "X1", "Y0", "Y1"),
                   help="box where people stood during mapping: every cell in it becomes free, keep it off the walls (repeat)")
    s.add_argument("--out", required=True, help="PGM to write")
    s.set_defaults(fn=cmd_base)
    s = sub.add_parser("cost", help="G and B50 grids for Nav2 from elevation patches")
    s.add_argument("elev", nargs="+")
    s.add_argument("--base", required=True)
    s.add_argument("--limit", required=True, help="force_limit.py JSON: theta_max and C_rr")
    s.add_argument("--out", required=True, help="folder for cost_G and cost_B50 (.pgm, .yaml)")
    s.add_argument("--patch-only", action="store_true", help="unknown outside the scanned box instead of the base grid")
    s.add_argument("--png", help="preview: height, G, B50")
    s.add_argument("--view", type=float, nargs=4, metavar=("X0", "X1", "Y0", "Y1"))
    s.set_defaults(fn=cmd_cost)
    s = sub.add_parser("params", help="Nav2 params copy with trinary_costmap: false on the global costmap")
    s.add_argument("src")
    s.add_argument("dst")
    s.set_defaults(fn=cmd_params)
    s = sub.add_parser("selftest")
    s.add_argument("--out", help="keep the synthetic scene's cost_G and cost_B50 in this folder")
    s.set_defaults(fn=lambda a: selftest(a.out))
    a = ap.parse_args()
    try:
        a.fn(a)
    except FloorError as e:
        sys.exit("real_costmap: %s" % e)


if __name__ == "__main__":
    main()
