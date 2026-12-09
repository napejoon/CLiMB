#!/usr/bin/env bash
# Does the graded cost actually reach the global costmap?
#
# This is the claim the whole design rests on - that Nav2's StaticLayer with
# trinary_costmap:false carries graded values through, so no C++ plugin is
# needed. If it does not, the graded condition is binary in all but name and
# every result comparing the two is meaningless.
set +u
source /opt/ros/jazzy/setup.bash
source ~/ramp_ws/install/setup.bash
MODE=${1:-graded}

pkill -9 -f "planner_server|cost_map_node|static_transform_publisher|lifecycle_manager" 2>/dev/null
sleep 1.5
setsid ros2 launch ramp_sim plan_only.launch.py mode:=$MODE > /tmp/chk.log 2>&1 < /dev/null &
sleep 12

python3 - <<'PY'
import time, numpy as np, rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

rclpy.init()
n = rclpy.create_node('costmap_check')
got = {}
q = QoSProfile(depth=1)
q.durability = DurabilityPolicy.TRANSIENT_LOCAL
q.reliability = ReliabilityPolicy.RELIABLE
for t in ('/map', '/global_costmap/costmap'):
    n.create_subscription(OccupancyGrid, t,
                          (lambda k: lambda m: got.setdefault(k, m))(t), q)
t0 = time.time()
while time.time() - t0 < 25 and len(got) < 2:
    rclpy.spin_once(n, timeout_sec=0.2)

for topic in ('/map', '/global_costmap/costmap'):
    if topic not in got:
        print(f"{topic}: ไม่ได้รับ")
        continue
    m = got[topic]
    a = np.array(m.data)
    mid = a[(a > 0) & (a < 99)]
    g = a.reshape(m.info.height, m.info.width)

    def at(x, y):
        return g[int((y - m.info.origin.position.y) / m.info.resolution),
                 int((x - m.info.origin.position.x) / m.info.resolution)]

    print(f"\n{topic}  {m.info.width}x{m.info.height}")
    print(f"  free={int((a==0).sum())}  graded={mid.size}  "
          f"lethal={int((a>=99).sum())}  unknown={int((a==-1).sum())}")
    if mid.size:
        print(f"  graded values: {mid.min()}..{mid.max()} "
              f"({np.unique(mid).size} distinct)")
    else:
        print("  *** no graded values - collapsed to binary ***")
    print(f"  lane A centre (2.7,+3.0) = {at(2.7, 3.0)}")
    print(f"  lane B centre (2.7, 0.0) = {at(2.7, 0.0)}")
    print(f"  flat ground   (1.0,+1.0) = {at(1.0, 1.0)}")
PY

pkill -9 -f "planner_server|cost_map_node|static_transform_publisher|lifecycle_manager" 2>/dev/null
