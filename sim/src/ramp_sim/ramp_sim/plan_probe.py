#!/usr/bin/env python3
"""Ask the running planner for one plan and report which lane it chose.

Reports what came back, including "no path". A condition that cannot reach the
goal is a result - it is the whole point of scenario S2, where the strict binary
threshold is supposed to fail.

    ros2 run ramp_sim plan_probe --ros-args -p sx:=0.0 -p sy:=1.0 -p gx:=11.0 -p gy:=1.0

With -p out:=PREFIX it also keeps what Nav2 used: PREFIX.path.csv (the plan's
x, y) and PREFIX.costmap.npz (the global costmap as NavFn saw it, 0..254, row
0 at the bottom). Given -p mode and -p tc_thresh as well, that costmap is
checked against the scene: same size and origin, never cheaper than the static
cost the scene and mode give, and lethal wherever the scene is. A planner left
over from an earlier run answers with its own scene's costmap, and that fails
the check ("map=BAD") instead of passing as a result.
"""
import math

import numpy as np
from scipy.ndimage import distance_transform_edt

import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathToPose
from nav2_msgs.srv import GetCostmap
from rclpy.action import ActionClient

from ramp_sim.geometry import (RES, SCENES, Params, build_elevation, goal_of, occupancy, route_of,
                               terrain_layers)


def static_cost(scene, mode, thr, cost_scale=1.0, feasibility=""):
    """What Nav2's StaticLayer makes of the scene's map (trinary_costmap false):
    v -> (v / 100) * 254 truncated, 100 -> 254. Also the grid origin."""
    X, Y, Z = build_elevation(scene)
    p = Params.from_fit(feasibility) if feasibility else Params()
    p.tc_thresh = thr
    p.cost_scale = cost_scale
    v = occupancy(mode, *terrain_layers(Z), p).astype(np.int64)
    st = np.where(v >= 100, 254, (v * 254) // 100)
    return st, (float(X[0, 0]), float(Y[0, 0]))


def fetch_costmap(n):
    cli = n.create_client(GetCostmap, "/global_costmap/get_costmap")
    if not cli.wait_for_service(timeout_sec=10):
        return None
    fut = cli.call_async(GetCostmap.Request())
    rclpy.spin_until_future_complete(n, fut, timeout_sec=15)
    r = fut.result()
    if r is None:
        return None
    m = r.map.metadata
    grid = np.array(r.map.data, dtype=np.uint8).reshape(m.size_y, m.size_x)
    return grid, (m.origin.position.x, m.origin.position.y), m.resolution


def check(grid, origin, st, st_origin):
    if grid.shape != st.shape or max(abs(a - b) for a, b in zip(origin, st_origin)) > 1e-3:
        return "BAD(size %dx%d, want %dx%d)" % (grid.shape[1], grid.shape[0], st.shape[1], st.shape[0])
    # Inflation only ever raises a cell, and never reaches past its radius
    # (0.70 m at most in any run here): out there the costmap is the static
    # cost exactly, which tells the three conditions apart (ramp B: 0 under
    # B50, graded under G, lethal under B30).
    far = distance_transform_edt(st != 254) * RES > 0.75
    bad = (int((grid < st).sum()) + int((grid[st == 254] != 254).sum())
           + int((grid[far] != st[far]).sum()))
    return "ok" if bad == 0 else "BAD(%d cells)" % bad


def keep(n, out, mode, scene, pts):
    """Save the plan and the costmap under out, check the costmap; returns
    the text appended to the RESULT line."""
    if not out and not mode:
        return ""
    got = fetch_costmap(n)
    if got is None:
        return " map=none"
    grid, origin, res = got
    tail = ""
    if mode:
        st, st_origin = static_cost(scene, mode, float(n.get_parameter("tc_thresh").value),
                                    float(n.get_parameter("cost_scale").value),
                                    str(n.get_parameter("feasibility_json").value))
        tail = " map=" + check(grid, origin, st, st_origin)
    if out:
        np.savez_compressed(out + ".costmap.npz", cost=grid, origin=np.array(origin),
                            resolution=res)
        with open(out + ".path.csv", "w") as f:
            f.write("x,y\n")
            f.writelines("%.3f,%.3f\n" % p for p in pts)
    return tail


def main():
    rclpy.init()
    n = rclpy.create_node("plan_probe")
    # Start and goal are the scene's unless given; the route is read against
    # the scene's own lanes and doors.
    n.declare_parameter("scene", "S1")
    scene = SCENES[n.get_parameter("scene").value]
    defaults = dict(zip(("sx", "sy", "gx", "gy"), (*scene.start, *goal_of(scene))))
    for k, v in defaults.items():
        n.declare_parameter(k, float(v))
    sx, sy, gx, gy = (float(n.get_parameter(k).value) for k in ("sx", "sy", "gx", "gy"))
    n.declare_parameter("out", "")
    n.declare_parameter("mode", "")
    n.declare_parameter("tc_thresh", 0.5)
    n.declare_parameter("cost_scale", 1.0)
    n.declare_parameter("feasibility_json", "")   # same file the cost node got
    out = n.get_parameter("out").value
    mode = n.get_parameter("mode").value

    ac = ActionClient(n, ComputePathToPose, "compute_path_to_pose")
    if not ac.wait_for_server(timeout_sec=20):
        print("RESULT no-planner")
        return

    def pose(x, y):
        p = PoseStamped()
        p.header.frame_id = "map"
        p.pose.position.x, p.pose.position.y = x, y
        p.pose.orientation.w = 1.0
        return p

    g = ComputePathToPose.Goal()
    g.goal = pose(gx, gy)
    g.start = pose(sx, sy)
    g.use_start = True
    g.planner_id = "GridBased"

    fut = ac.send_goal_async(g)
    rclpy.spin_until_future_complete(n, fut, timeout_sec=20)
    gh = fut.result()
    if gh is None or not gh.accepted:
        print("RESULT rejected")
        return
    rf = gh.get_result_async()
    rclpy.spin_until_future_complete(n, rf, timeout_sec=30)
    res = rf.result()
    poses = res.result.path.poses if res else []
    if not poses:
        print("RESULT no-path%s" % keep(n, out, mode, scene, []))
        return

    pts = [(p.pose.position.x, p.pose.position.y) for p in poses]
    length = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
    tail = keep(n, out, mode, scene, pts)
    print("RESULT ok lane=%s len=%.2f n=%d%s" % (route_of(scene, pts), length, len(poses), tail))

    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
