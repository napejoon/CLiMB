#!/usr/bin/env python3
"""Drive to the goal and, if the robot stops short, report where and why.

Written after a stuck robot was diagnosed from a screenshot and the diagnosis
turned out to be a guess: the corridor that was measured too narrow was not on
the route the planner had chosen. This records the actual trajectory, the
commands being sent while it was stuck, and the costmap around the stopping
point, so the next answer comes from the run rather than from a picture.
"""
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from ramp_sim.geometry import SCENES, goal_of, route_of


def main():
    rclpy.init()
    n = rclpy.create_node("stuck_probe")
    n.declare_parameter("scene", "S1")
    scene = SCENES[n.get_parameter("scene").value]
    for k, v in (*zip(("gx", "gy"), goal_of(scene)), ("timeout_s", 90.0)):
        n.declare_parameter(k, float(v))
    gx = float(n.get_parameter("gx").value)
    gy = float(n.get_parameter("gy").value)
    tmo = float(n.get_parameter("timeout_s").value)

    st = {"traj": [], "cmd": [], "plan": None, "map": None}

    def on_gt(m):
        p = m.pose.pose.position
        st["traj"].append((time.time(), p.x, p.y))

    def on_cmd(m):
        st["cmd"].append((time.time(), m.linear.x, m.angular.z))

    n.create_subscription(Odometry, "/ground_truth/odom", on_gt, 20)
    n.create_subscription(Twist, "/cmd_vel", on_cmd, 20)
    n.create_subscription(Path, "/plan", lambda m: st.__setitem__("plan", m), 5)
    q = QoSProfile(depth=1)
    q.durability = DurabilityPolicy.TRANSIENT_LOCAL
    q.reliability = ReliabilityPolicy.RELIABLE
    n.create_subscription(OccupancyGrid, "/global_costmap/costmap",
                          lambda m: st.__setitem__("map", m), q)

    ac = ActionClient(n, NavigateToPose, "navigate_to_pose")
    if not ac.wait_for_server(timeout_sec=40):
        print("no bt_navigator")
        return

    g = NavigateToPose.Goal()
    g.pose = PoseStamped()
    g.pose.header.frame_id = "map"
    g.pose.pose.position.x = gx
    g.pose.pose.position.y = gy
    g.pose.pose.orientation.w = 1.0

    t0 = time.time()
    fut = ac.send_goal_async(g)
    rclpy.spin_until_future_complete(n, fut, timeout_sec=20)
    gh = fut.result()
    if gh is None or not gh.accepted:
        print("goal rejected")
        return
    rf = gh.get_result_async()
    while rclpy.ok() and not rf.done() and time.time() - t0 < tmo:
        rclpy.spin_once(n, timeout_sec=0.1)

    tr = st["traj"]
    if not tr:
        print("no ground-truth odometry - the robot never reported a pose")
        return
    xs = np.array([p[1] for p in tr])
    ys = np.array([p[2] for p in tr])
    print(f"start      ({xs[0]:+.2f}, {ys[0]:+.2f})")
    print(f"end        ({xs[-1]:+.2f}, {ys[-1]:+.2f})")
    print(f"travelled  {np.hypot(np.diff(xs), np.diff(ys)).sum():.2f} m over {time.time()-t0:.0f} s")

    # Where did it stop making progress? Last time it was more than 5 cm from
    # where it finished.
    d_end = np.hypot(xs - xs[-1], ys - ys[-1])
    moving = np.where(d_end > 0.05)[0]
    if len(moving):
        i = moving[-1]
        print(f"stalled at ({xs[i]:+.2f}, {ys[i]:+.2f}) after {tr[i][0]-t0:.0f} s")
        sx, sy = xs[i], ys[i]
    else:
        print("never moved")
        sx, sy = xs[0], ys[0]

    on = [ln.name for ln in scene.lanes if abs(sy - ln.yc) <= ln.width / 2 and sx >= 2.0]
    print(f"           that is on lane {on[0]}" if on else
          "           that is between lanes / on open ground")

    cmd = [c for c in st["cmd"] if c[0] > tr[max(0, len(tr) - 40)][0]]
    if cmd:
        v = np.array([c[1] for c in cmd])
        w = np.array([c[2] for c in cmd])
        print(f"last commands: v {v.min():+.2f}..{v.max():+.2f}  "
              f"w {w.min():+.2f}..{w.max():+.2f}  ({len(cmd)} msgs)")
        if np.abs(v).max() < 0.02 and np.abs(w).max() < 0.02:
            print("           controller was commanding zero - it gave up, "
                  "the robot is not being pushed against anything")
        else:
            print("           controller was still commanding motion - "
                  "the robot is physically stuck")
    else:
        print("last commands: none on /cmd_vel")

    m = st["map"]
    if m is not None:
        g2 = np.array(m.data).reshape(m.info.height, m.info.width)
        r = int((sy - m.info.origin.position.y) / m.info.resolution)
        c = int((sx - m.info.origin.position.x) / m.info.resolution)
        win = g2[max(0, r - 6):r + 7, max(0, c - 6):c + 7]
        print(f"costmap at the stall point: {g2[r, c]}  "
              f"(0.6 m around: min {win.min()} max {win.max()})")

    if st["plan"] is not None and st["plan"].poses:
        pp = st["plan"].poses
        px = [p.pose.position.x for p in pp]
        py = [p.pose.position.y for p in pp]
        print(f"the plan it was following went by {route_of(scene, list(zip(px, py)))}")

    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
