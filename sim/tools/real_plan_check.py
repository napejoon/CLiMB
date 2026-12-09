#!/usr/bin/env python3
"""What the robot's own planner makes of a real_costmap.py grid, without the robot.

Starts map_server and planner_server of the robot's Nav2 with the robot's parameters, in a
DDS domain of their own and on loopback only. No localizer, no controller, no LiDAR, no
motor driver: nothing here can move the robot or be heard by the nodes that do.

  python3 real_plan_check.py COST.yaml PARAMS.yaml OUT [--ref cost_G.yaml] "SX SY GX GY" ...

PARAMS is the robot's Nav2 file after `real_costmap.py params`. The check runs it without
the global obstacle layer: that layer waits for a LiDAR cloud, and it only ever adds cost.

Three answers, one line each:
  CHECK map      /map is the grid as written, cell for cell (map_server "raw" mode)
  CHECK costmap  away from walls the global costmap is that grid scaled to 0..254, so a
                 cost of 1..99 survived (trinary_costmap: false reached the costmap)
  PLAN n         the path NavFn returns from (SX, SY) to (GX, GY) in the map frame: its
                 length, and the highest occupancy of the --ref grid along it, which tells
                 the ramps apart whichever grid was planned on
Writes OUT.costmap.npz, OUT.<n>.path.csv and OUT.nav2.log. Exit 0 only if both checks hold
and every plan has a path.
"""
import argparse
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_costmap as rc  # noqa: E402

LIB = "/opt/ros/jazzy/lib"
WITH_OBSTACLES = 'plugins: ["static_layer", "obstacle_layer", "inflation_layer"]'
STATIC_ONLY = 'plugins: ["static_layer", "inflation_layer"]'
FAR = 0.55      # m from a lethal cell: past the 0.40 m inflation radius of the robot's file


def static_cost(occ):
    """StaticLayer::interpretValue with trinary_costmap false and unknown tracked."""
    return np.where(occ < 0, 255, np.where(occ >= 100, 254, (occ / 100.0 * 254).astype(np.int64)))


def spin_until(node, done, seconds):
    import rclpy
    end = time.time() + seconds
    while not done() and time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.2)
    return done()


def probe(want, origin, ref, out, plans):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav2_msgs.action import ComputePathToPose
    from nav2_msgs.srv import GetCostmap
    from nav_msgs.msg import OccupancyGrid
    from rclpy.action import ActionClient
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

    rclpy.init()
    node = rclpy.create_node("real_plan_check")
    ok = True

    got = []
    node.create_subscription(OccupancyGrid, "/map", got.append, QoSProfile(
        depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
    if not spin_until(node, lambda: got, 60):
        print("CHECK map: BAD, no /map in 60 s")
        return False
    m = got[0].info
    grid = np.array(got[0].data, np.int16).reshape(m.height, m.width)
    same = (grid.shape == want.shape and abs(m.resolution - 2 * rc.RES) < 1e-6
            and math.hypot(m.origin.position.x - origin[0], m.origin.position.y - origin[1]) < 1e-6)
    diff = int((grid != want).sum()) if same else -1
    priced = int(((want > 0) & (want < 100)).sum())
    print("CHECK map: %s, %dx%d, %d cells priced 1..99, %d cells differ from the file"
          % ("ok" if diff == 0 else "BAD", m.width, m.height, priced, diff))
    ok &= diff == 0

    ac = ActionClient(node, ComputePathToPose, "compute_path_to_pose")
    if not ac.wait_for_server(timeout_sec=60):
        print("CHECK costmap: BAD, planner_server did not come up (see %s.nav2.log)" % out)
        return False
    cli = node.create_client(GetCostmap, "/global_costmap/get_costmap")
    st = static_cost(want)
    cost, end = None, time.time() + 60
    while time.time() < end:                    # the first update after activation can lag
        fut = cli.call_async(GetCostmap.Request())
        rclpy.spin_until_future_complete(node, fut, timeout_sec=10)
        r = fut.result()
        if r is not None and (r.map.metadata.size_y, r.map.metadata.size_x) == want.shape:
            cost = np.array(r.map.data, np.uint8).reshape(want.shape).astype(np.int64)
            if (cost == 254).sum() >= (st == 254).sum() > 0 or (st == 254).sum() == 0:
                break
        time.sleep(1.0)
    if cost is None:
        print("CHECK costmap: BAD, the global costmap never took the map's size")
        return False
    np.savez_compressed(out + ".costmap.npz", cost=cost, static=st, origin=np.array(origin), resolution=2 * rc.RES)
    far = distance_transform_edt(st != 254) * 2 * rc.RES > FAR
    mid = far & (st > 0) & (st < 254)
    bad = int((cost[far] != st[far]).sum())
    # a priced cell the costmap dropped to free differs from the scaled grid, so 0 covers it
    print("CHECK costmap: %s, %d cells further than %.2f m from a wall, %d of them priced, %d differ "
          "from the grid scaled to 0..254 (priced cells read %s)"
          % ("ok" if bad == 0 else "BAD", int(far.sum()), FAR, int(mid.sum()), bad,
             "%d..%d" % (cost[mid].min(), cost[mid].max()) if mid.any() else "none in this grid"))
    ok &= bad == 0

    def pose(x, y):
        p = PoseStamped()
        p.header.frame_id = "map"
        p.pose.position.x, p.pose.position.y = x, y
        p.pose.orientation.w = 1.0
        return p

    for k, (sx, sy, gx, gy) in enumerate(plans, 1):
        goal = ComputePathToPose.Goal()
        goal.start, goal.goal, goal.use_start, goal.planner_id = pose(sx, sy), pose(gx, gy), True, "GridBased"
        fut = ac.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=20)
        handle = fut.result()
        res = None
        if handle is not None and handle.accepted:
            rf = handle.get_result_async()
            rclpy.spin_until_future_complete(node, rf, timeout_sec=30)
            res = rf.result()
        pts = [(p.pose.position.x, p.pose.position.y) for p in res.result.path.poses] if res else []
        if not pts:
            print("PLAN %d: (%.2f, %.2f) -> (%.2f, %.2f) no path" % (k, sx, sy, gx, gy))
            ok = False
            continue
        with open("%s.%d.path.csv" % (out, k), "w") as f:
            f.write("x,y\n")
            f.writelines("%.3f,%.3f\n" % p for p in pts)
        a = np.array(pts)
        rows = np.clip(((a[:, 1] - origin[1]) / (2 * rc.RES)).astype(int), 0, want.shape[0] - 1)
        cols = np.clip(((a[:, 0] - origin[0]) / (2 * rc.RES)).astype(int), 0, want.shape[1] - 1)
        print("PLAN %d: (%.2f, %.2f) -> (%.2f, %.2f) length %.2f m, highest ref occupancy on the path %d, "
              "highest costmap value %d" % (k, sx, sy, gx, gy, float(np.hypot(*np.diff(a, axis=0).T).sum()),
                                            int(ref[rows, cols].max()), int(cost[rows, cols].max())))
    node.destroy_node()
    rclpy.shutdown()
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cost", help="cost_G.yaml or cost_B50.yaml from real_costmap.py cost")
    ap.add_argument("params", help="the robot's Nav2 parameters after real_costmap.py params")
    ap.add_argument("out", help="prefix of the files written")
    ap.add_argument("plans", nargs="+", metavar='"SX SY GX GY"', help="start and goal in the map frame, m")
    ap.add_argument("--ref", help="grid whose occupancy is read along each path (default: cost)")
    a = ap.parse_args()
    plans = [tuple(float(v) for v in s.split()) for s in a.plans]
    if any(len(p) != 4 for p in plans):
        sys.exit('each plan is four numbers in one argument: "SX SY GX GY"')
    want, origin = rc.read_base(a.cost)
    ref, ref_origin = rc.read_base(a.ref) if a.ref else (want, origin)
    if ref.shape != want.shape or ref_origin != origin:
        sys.exit("--ref is another grid: %s at %s, not %s at %s" % (ref.shape, ref_origin, want.shape, origin))
    with open(a.params, encoding="utf-8") as f:
        text = f.read()
    if text.count(WITH_OBSTACLES) != 1:
        sys.exit("%s: expected one line %s" % (a.params, WITH_OBSTACLES))

    # a domain of its own, loopback only: set before rclpy starts in this process too
    for k in ("FASTRTPS_DEFAULT_PROFILES_FILE", "ROS_STATIC_PEERS", "ROS_LOCALHOST_ONLY"):
        os.environ.pop(k, None)
    os.environ["ROS_DOMAIN_ID"] = os.environ.get("CHECK_DOMAIN", "77")
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"

    sx, sy = plans[0][:2]
    with tempfile.TemporaryDirectory() as tmp, open(a.out + ".nav2.log", "w") as log:
        params = os.path.join(tmp, "params.yaml")
        with open(params, "w", encoding="utf-8") as f:
            f.write(text.replace(WITH_OBSTACLES, STATIC_ONLY))
        tfp = LIB + "/tf2_ros/static_transform_publisher"
        cmds = [
            [LIB + "/nav2_map_server/map_server", "--ros-args", "-p", "yaml_filename:=" + os.path.abspath(a.cost)],
            [tfp, "--frame-id", "map", "--child-frame-id", "odom"],
            # the costmap only needs a robot pose inside the map; the plans carry their own start
            [tfp, "--x", str(sx), "--y", str(sy), "--frame-id", "odom", "--child-frame-id", "base_link"],
            [LIB + "/nav2_planner/planner_server", "--ros-args", "--params-file", params],
            [LIB + "/nav2_lifecycle_manager/lifecycle_manager", "--ros-args", "-p", "autostart:=true",
             "-p", "node_names:=['map_server', 'planner_server']"],
        ]
        procs = []
        try:
            for c in cmds:
                if c is cmds[-1]:
                    time.sleep(3.0)             # the servers first, then the manager that activates them
                procs.append(subprocess.Popen(c, stdout=log, stderr=subprocess.STDOUT))
            ok = probe(want, origin, ref, a.out, plans)
        finally:
            for p in procs:
                p.terminate()
            for p in procs:
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    p.kill()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
