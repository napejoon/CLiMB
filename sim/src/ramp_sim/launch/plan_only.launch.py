"""Planner only: cost map + TF + planner_server. No Gazebo, no robot.

Which lane a plan takes is decided by the cost map and the planner and by
nothing else, so testing that claim needs neither physics nor a robot. Running
it this way takes seconds instead of a minute, and it removes every moving part
that could otherwise explain a difference between conditions.

    ros2 launch ramp_sim plan_only.launch.py mode:=graded
    ros2 launch ramp_sim plan_only.launch.py mode:=binary tc_thresh:=0.3
    ros2 launch ramp_sim plan_only.launch.py mode:=graded scene:=S2
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory("ramp_sim")
    params = os.path.join(pkg, "config", "nav2_params.yaml")

    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="graded"),
        DeclareLaunchArgument("tc_thresh", default_value="0.5"),
        DeclareLaunchArgument("scene", default_value="S1"),
        # another Nav2 parameter file, e.g. with the inflation swept
        DeclareLaunchArgument("params_file", default_value=params),
        DeclareLaunchArgument("cost_scale", default_value="1.0"),
        # fit_feasibility.py --out: Steve's measured theta_max (all modes) and
        # p_fail (mode risk). Empty = the defaults of the RESULTS tables.
        DeclareLaunchArgument("feasibility", default_value=""),
        DeclareLaunchArgument("x", default_value="0.0"),
        DeclareLaunchArgument("y", default_value="1.0"),

        Node(package="ramp_sim", executable="cost_map_node", output="screen",
             parameters=[{"mode": LaunchConfiguration("mode"),
                          "tc_thresh": LaunchConfiguration("tc_thresh"),
                          "scene": LaunchConfiguration("scene"),
                          "cost_scale": LaunchConfiguration("cost_scale"),
                          "feasibility_json": LaunchConfiguration("feasibility")}]),

        # The planner needs a pose to plan from. Where the robot "is" only has
        # to be consistent here, so a static transform stands in for a localizer.
        Node(package="tf2_ros", executable="static_transform_publisher",
             arguments=["--frame-id", "map", "--child-frame-id", "odom"]),
        Node(package="tf2_ros", executable="static_transform_publisher",
             arguments=["--x", LaunchConfiguration("x"),
                        "--y", LaunchConfiguration("y"),
                        "--frame-id", "odom", "--child-frame-id", "base_footprint"]),

        Node(package="nav2_planner", executable="planner_server",
             name="planner_server", output="screen",
             parameters=[LaunchConfiguration("params_file")]),
        TimerAction(period=3.0, actions=[
            Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
                 name="lifecycle_manager_planner", output="screen",
                 parameters=[{"autostart": True,
                              "node_names": ["planner_server"]}]),
        ]),
    ])
