#!/usr/bin/env python3
"""Send one NavigateToPose goal and report what the robot actually did.

The planner trials answer "which lane gets planned". This answers "which lane
got driven, and how steep was it under the wheels" - measured from the robot's
pitch in the ground-truth pose, not from the plan, so a plan the robot could not
follow shows up as a plan the robot did not follow.

With -p out:=PREFIX it keeps the drive too: PREFIX.track.csv (ground truth at
20 Hz: seconds since the goal was sent, x, y, z, pitch in degrees, nose-down
positive as ROS has it) and PREFIX.plan.csv (the first plan the navigator got).
"""
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry, Path
from rclpy.action import ActionClient

from ramp_sim.geometry import SCENES, goal_of, route_of


def rpy(q):
    sinp = 2.0 * (q.w * q.y - q.z * q.x)
    pitch = math.asin(max(-1.0, min(1.0, sinp)))
    return pitch


def main():
    rclpy.init()
    n = rclpy.create_node("drive_probe")
    n.declare_parameter("scene", "S1")
    scene = SCENES[n.get_parameter("scene").value]
    for k, v in zip(("gx", "gy"), goal_of(scene)):
        n.declare_parameter(k, float(v))
    n.declare_parameter("mode", "?")
    n.declare_parameter("timeout_s", 150.0)
    gx = float(n.get_parameter("gx").value)
    gy = float(n.get_parameter("gy").value)
    mode = n.get_parameter("mode").value
    tmo = float(n.get_parameter("timeout_s").value)
    n.declare_parameter("out", "")
    out = n.get_parameter("out").value

    track = {"pitch": 0.0, "pts": [], "last": None, "rows": [], "t0": None, "plan": None}

    def on_gt(m):
        p = m.pose.pose
        pitch = math.degrees(rpy(p.orientation))
        track["pitch"] = max(track["pitch"], abs(pitch))
        track["last"] = (p.position.x, p.position.y)
        # The lane or door is read the way the plans are (route_of), from
        # where the robot actually went.
        track["pts"].append(track["last"])
        if out and track["t0"] is not None:
            t = time.time() - track["t0"]
            if not track["rows"] or t - track["rows"][-1][0] >= 0.05:
                track["rows"].append((t, p.position.x, p.position.y, p.position.z, pitch))

    def on_plan(m):
        if track["plan"] is None and track["t0"] is not None and m.poses:
            track["plan"] = [(q.pose.position.x, q.pose.position.y) for q in m.poses]

    n.create_subscription(Odometry, "/ground_truth/odom", on_gt, 20)
    if out:
        n.create_subscription(Path, "/plan", on_plan, 5)

    ac = ActionClient(n, NavigateToPose, "navigate_to_pose")
    if not ac.wait_for_server(timeout_sec=40):
        print(f"DRIVE {mode:<7} -           -           -       no-bt-navigator")
        return

    # Do not send the goal before ground truth arrives. Finding the action
    # server says nothing about the /ground_truth/odom subscription: 18 of 90
    # tracks on 3 Nov began ~2 s after the goal, with the robot already up to
    # 0.94 m along - discovery had not matched the bridge yet. Times, pitch and
    # lane were unaffected; the recorded path was missing its start.
    t_wait = time.time()
    while rclpy.ok() and track["last"] is None and time.time() - t_wait < 15.0:
        rclpy.spin_once(n, timeout_sec=0.1)
    if track["last"] is None:
        print(f"DRIVE {mode:<7} -           -           -       no-ground-truth")
        return

    g = NavigateToPose.Goal()
    g.pose = PoseStamped()
    g.pose.header.frame_id = "map"
    g.pose.pose.position.x = gx
    g.pose.pose.position.y = gy
    g.pose.pose.orientation.w = 1.0

    t0 = time.time()
    track["t0"] = t0
    fut = ac.send_goal_async(g)
    rclpy.spin_until_future_complete(n, fut, timeout_sec=20)
    gh = fut.result()
    if gh is None or not gh.accepted:
        print(f"DRIVE {mode:<7} -           -           -       rejected")
        return

    rf = gh.get_result_async()
    while rclpy.ok() and not rf.done() and time.time() - t0 < tmo:
        rclpy.spin_once(n, timeout_sec=0.1)

    dt = time.time() - t0
    lane = route_of(scene, track["pts"])
    if out:
        with open(out + ".track.csv", "w") as f:
            f.write("t_s,x,y,z,pitch_deg\n")
            f.writelines("%.2f,%.3f,%.3f,%.4f,%.2f\n" % r for r in track["rows"])
        with open(out + ".plan.csv", "w") as f:
            f.write("x,y\n")
            f.writelines("%.3f,%.3f\n" % q for q in track["plan"] or [])
    if not rf.done():
        print(f"DRIVE {mode:<7} {lane:<11} {track['pitch']:5.1f} deg   {dt:5.1f}s  timeout")
        return
    status = rf.result().status
    # 4 == SUCCEEDED in action_msgs/GoalStatus
    verdict = "reached" if status == 4 else f"status={status}"
    if track["last"]:
        verdict += "  end=(%.1f, %.1f)" % track["last"]
    print(f"DRIVE {mode:<7} {lane:<11} {track['pitch']:5.1f} deg   {dt:5.1f}s  {verdict}")

    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
