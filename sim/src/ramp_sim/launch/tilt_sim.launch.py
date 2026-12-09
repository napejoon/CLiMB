"""The simulated robot on the tilt board, headless, without Nav2.

    ros2 launch ramp_sim tilt_sim.launch.py world:=/tmp/tilt_14.world lat:=0.10 heading:=3

Only what tilt_trial needs: Gazebo, the robot at the start line (0.50 m before
the joint, on the 0.098 m approach), and a bridge for /cmd_vel, /odom (wheel
odometry, the DiffDrive plugin) and /ground_truth/odom (stands in for
FAST-LIO). No Nav2: tilt_trial refuses to drive while anything else publishes
/cmd_vel, exactly as on the robot.
"""
import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    world = LaunchConfiguration("world").perform(context)
    lat = float(LaunchConfiguration("lat").perform(context))
    heading = math.radians(float(LaunchConfiguration("heading").perform(context)))
    urdf = os.path.join(get_package_share_directory("ramp_sim"), "urdf", "robot.urdf")
    return [
        ExecuteProcess(cmd=["gz", "sim", "-s", "-r", "-v", "2", world], output="screen"),
        Node(package="ros_gz_sim", executable="create", output="screen",
             arguments=["-name", "ramp_bot", "-file", urdf, "-x", "-0.5", "-y", str(lat),
                        "-z", "0.16", "-Y", str(heading)]),
        Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
             arguments=["/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
                        "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
                        "/ground_truth/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
                        "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("world", description="from python3 -m ramp_sim.tilt_world ANGLE"),
        DeclareLaunchArgument("lat", default_value="0.0", description="lateral start offset, m"),
        DeclareLaunchArgument("heading", default_value="0.0", description="heading offset, deg"),
        OpaqueFunction(function=setup),
    ])
