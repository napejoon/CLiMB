#!/usr/bin/env python3
"""Publish the terrain cost as an OccupancyGrid for Nav2's StaticLayer.

The guide writes a costmap_2d plugin in C++ because ROS 1's StaticLayer
thresholds everything to 0/1. Nav2's does not have to: with

    trinary_costmap: false
    lethal_cost_threshold: 100

StaticLayer maps an OccupancyGrid value v to (v / 100) * 254, so a graded 1..99
arrives in the costmap as a graded 2..251 and never as 253, which planners read
as "the robot is already in collision". So there is no plugin here - the layer
Nav2 already ships does the job, and one less piece of C++ is one less thing
that can be wrong.

Where the elevation comes from is a separate question from what the cost does
with it. This node takes it from the known ramp geometry, which makes the slope
exact rather than estimated - the same isolation the guide buys by using
ground-truth pose (section 1.3). Swapping in a real elevation source later means
replacing one function, not the cost or the plumbing.

    ros2 run ramp_sim cost_map_node --ros-args -p mode:=graded
    ros2 run ramp_sim cost_map_node --ros-args -p mode:=binary -p tc_thresh:=0.3
    ros2 run ramp_sim cost_map_node --ros-args -p mode:=risk -p feasibility_json:=fit.json

feasibility_json (from sim/tools/fit_feasibility.py --out) replaces the 18 deg
default theta_max with Steve's measured one for every mode; mode risk prices by
the measured p_fail and needs it. Empty = the defaults the RESULTS tables used.
"""
import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from ramp_sim.geometry import (RES, SCENES, Params, build_elevation, occupancy,
                               terrain_layers)


class CostMapNode(Node):
    def __init__(self):
        super().__init__("ramp_cost_map")
        self.declare_parameter("mode", "graded")
        self.declare_parameter("tc_thresh", 0.5)
        self.declare_parameter("scene", "S1")
        # Nav2's NavFn hard-codes COST_NEUTRAL 50 and COST_FACTOR 0.8 as
        # #defines in navfn.hpp, so the guide's 8.3 lever does not exist here.
        # The only way to change how much a slope is worth is the cost function,
        # which is where 9.5's sensitivity sweep belongs anyway.
        self.declare_parameter("cost_scale", 1.0)
        self.declare_parameter("frame_id", "map")
        self.declare_parameter("period_s", 2.0)
        self.declare_parameter("feasibility_json", "")
        self.declare_parameter("c_rr", -1.0)        # < 0: keep Params.c_rr

        mode = self.get_parameter("mode").value
        thr = float(self.get_parameter("tc_thresh").value)
        scene = str(self.get_parameter("scene").value)
        if scene not in SCENES:
            raise ValueError("scene must be one of %s, got %r" % (list(SCENES), scene))
        if mode not in ("graded", "binary", "risk"):
            raise ValueError("mode must be 'graded', 'binary' or 'risk', got %r" % mode)
        feas = str(self.get_parameter("feasibility_json").value)
        c_rr = float(self.get_parameter("c_rr").value)
        if mode == "risk" and not feas:
            raise ValueError("mode risk needs feasibility_json: no p_fail without trials")

        X, Y, Z = build_elevation(scene)
        self.origin = (float(X[0, 0]), float(Y[0, 0]))
        slope, step, rough, grade = terrain_layers(Z)
        p = Params.from_fit(feas, c_rr if c_rr >= 0 else None) if feas else Params()
        if not feas and c_rr >= 0:
            p.c_rr = c_rr
        p.tc_thresh = thr
        p.cost_scale = float(self.get_parameter("cost_scale").value)
        if not 0.0 < p.cost_scale <= 1.0:
            raise ValueError("cost_scale must be in (0, 1], got %r" % p.cost_scale)
        occ = occupancy(mode, slope, step, rough, grade, p)

        self.msg = self._to_grid(occ.astype(np.int8))

        # TRANSIENT_LOCAL so StaticLayer gets the map even if it subscribes late,
        # which it usually does - it is configured during the lifecycle bringup.
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST)
        self.pub = self.create_publisher(OccupancyGrid, "/map", qos)
        self.pub.publish(self.msg)

        n_free = int((occ == 0).sum())
        n_leth = int((occ >= 100).sum())
        n_grad = int(((occ > 0) & (occ < 100)).sum())
        self.get_logger().info(
            "mode=%s tc_thresh=%.2f cost_scale=%.2f c_rr=%.3f theta_max=%.2f deg%s scene=%s | "
            "%dx%d @ %.2f m | free %d, graded %d, lethal %d"
            % (mode, thr, p.cost_scale, p.c_rr, np.degrees(p.slope_max),
               " (measured: %s)" % feas if feas else " (default)", scene,
               self.msg.info.width, self.msg.info.height, RES, n_free, n_grad, n_leth))
        if mode == "graded" and n_grad == 0:
            self.get_logger().warn(
                "graded mode produced no graded cells - the map is binary in all "
                "but name; check slope_free/slope_max against the actual slopes")

        # Republish slowly: latching covers subscribers that arrive late, but a
        # costmap restarted mid-run would otherwise sit empty forever.
        self.create_timer(float(self.get_parameter("period_s").value), self._tick)

    def _to_grid(self, occ):
        m = OccupancyGrid()
        m.header.frame_id = self.get_parameter("frame_id").value
        m.info.resolution = RES
        m.info.height, m.info.width = occ.shape
        m.info.origin.position.x, m.info.origin.position.y = self.origin
        m.info.origin.orientation.w = 1.0
        m.data = occ.ravel(order="C").tolist()
        return m

    def _tick(self):
        self.msg.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(self.msg)


def main():
    rclpy.init()
    node = CostMapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
