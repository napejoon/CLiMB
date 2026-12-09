#!/usr/bin/env python3
"""Relay Gazebo's ground-truth pose as the map->odom transform.

The DiffDrive plugin already publishes odom->base_footprint from wheel
integration. This node supplies the missing map->odom so the tree is complete,
computed as (ground truth) * (wheel odom)^-1, which makes map->base_footprint
exactly the true pose while leaving odom->base_footprint continuous - the shape
a real localizer produces, with the error set to zero.

Guide 1.3 uses ground truth for the same reason: the experiment compares cost
functions, and localization error would land in the same numbers.
"""
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster
import numpy as np


def yaw_of(q):
    return np.arctan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class GtTf(Node):
    def __init__(self):
        super().__init__("gt_tf")
        self.bc = TransformBroadcaster(self)
        self.odom = None
        self.create_subscription(Odometry, "/odom", self._odom, 20)
        self.create_subscription(Odometry, "/ground_truth/odom", self._gt, 20)
        self.get_logger().info("relaying ground truth as map->odom")

    def _odom(self, m):
        self.odom = m

    def _gt(self, gt):
        if self.odom is None:
            return
        # map->base from truth, odom->base from wheels; map->odom is the residual
        gx, gy, gth = gt.pose.pose.position.x, gt.pose.pose.position.y, yaw_of(gt.pose.pose.orientation)
        ox, oy, oth = (self.odom.pose.pose.position.x, self.odom.pose.pose.position.y,
                       yaw_of(self.odom.pose.pose.orientation))
        dth = gth - oth
        c, s = np.cos(dth), np.sin(dth)
        tx = gx - (c * ox - s * oy)
        ty = gy - (s * ox + c * oy)

        t = TransformStamped()
        t.header.stamp = gt.header.stamp
        t.header.frame_id = "map"
        t.child_frame_id = "odom"
        t.transform.translation.x = float(tx)
        t.transform.translation.y = float(ty)
        t.transform.rotation.z = float(np.sin(dth / 2.0))
        t.transform.rotation.w = float(np.cos(dth / 2.0))
        self.bc.sendTransform(t)


def main():
    rclpy.init()
    n = GtTf()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
