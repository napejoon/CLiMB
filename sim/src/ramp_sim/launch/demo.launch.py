"""Ramp demo: Gazebo + Nav2, with the cost mode as the only thing that changes.

    ros2 launch ramp_sim demo.launch.py mode:=graded
    ros2 launch ramp_sim demo.launch.py mode:=binary
    ros2 launch ramp_sim demo.launch.py mode:=binary tc_thresh:=0.3
    ros2 launch ramp_sim demo.launch.py mode:=graded scene:=S2 y:=1.0

scene names one Scene in geometry.py; the world is worlds/<scene>.world, made
from the same Scene by gen_world, and x/y must be that scene's start.

Localization is Gazebo ground truth relayed as map->odom, for the reason the
guide gives in 1.3: with real localization, a route that changed because the
cost changed is indistinguishable from a route that changed because the pose
drifted.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory("ramp_sim")
    params = os.path.join(pkg, "config", "nav2_params.yaml")
    urdf = os.path.join(pkg, "urdf", "robot.urdf")
    rviz = os.path.join(pkg, "rviz", "demo.rviz")

    mode = LaunchConfiguration("mode")
    tc_thresh = LaunchConfiguration("tc_thresh")
    scene = LaunchConfiguration("scene")
    feasibility = LaunchConfiguration("feasibility")
    start_x = LaunchConfiguration("x")
    start_y = LaunchConfiguration("y")

    with open(urdf) as f:
        robot_desc = f.read()

    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
        launch_arguments={
            # -s runs the server without the GUI: needed for batch trials and
            # for checking the stack without a display.
            "gz_args": PythonExpression([
                "('-s ' if '", LaunchConfiguration("headless"),
                "'.lower() in ('true','1') else '') + '-r -v 2 ",
                os.path.join(pkg, "worlds"), "/", scene, ".world'"]),
            "on_exit_shutdown": "true",
        }.items(),
    )

    spawn = Node(
        package="ros_gz_sim", executable="create", output="screen",
        arguments=["-name", "ramp_bot", "-file", urdf,
                   "-x", start_x, "-y", start_y, "-z", "0.15"],
    )

    # Only the topics Nav2 and RViz actually need. Bridging more costs frame
    # time for nothing.
    bridge = Node(
        package="ros_gz_bridge", executable="parameter_bridge", output="screen",
        arguments=[
            "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            "/ground_truth/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            "/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            # DiffDrive publishes odom->base_footprint here. Without it the TF
            # tree splits in two and every costmap sits empty forever, waiting
            # on a transform that is never going to arrive.
            "/tf_gz@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
        ],
        remappings=[("/tf_gz", "/tf")],
        parameters=[{"use_sim_time": True}],
    )

    rsp = Node(
        package="robot_state_publisher", executable="robot_state_publisher",
        output="screen",
        parameters=[{"robot_description": robot_desc, "use_sim_time": True}],
    )

    gt_tf = Node(
        package="ramp_sim", executable="gt_tf_node", output="screen",
        parameters=[{"use_sim_time": True}],
    )

    cost_map = Node(
        package="ramp_sim", executable="cost_map_node", output="screen",
        parameters=[{"use_sim_time": True, "mode": mode,
                     "tc_thresh": tc_thresh, "scene": scene,
                     "feasibility_json": feasibility}],
    )

    nav2_nodes = [
        Node(package="nav2_planner", executable="planner_server", name="planner_server",
             output="screen", parameters=[params, {"use_sim_time": True}]),
        Node(package="nav2_controller", executable="controller_server", name="controller_server",
             output="screen", parameters=[params, {"use_sim_time": True}],
             remappings=[("cmd_vel", "cmd_vel_nav")]),
        Node(package="nav2_behaviors", executable="behavior_server", name="behavior_server",
             output="screen", parameters=[params, {"use_sim_time": True}]),
        Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator",
             output="screen", parameters=[params, {"use_sim_time": True}]),
        Node(package="nav2_velocity_smoother", executable="velocity_smoother",
             name="velocity_smoother", output="screen",
             parameters=[params, {"use_sim_time": True}],
             remappings=[("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", "cmd_vel")]),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
             name="lifecycle_manager_navigation", output="screen",
             parameters=[{"use_sim_time": True, "autostart": True,
                          "node_names": ["planner_server", "controller_server",
                                         "behavior_server", "bt_navigator",
                                         "velocity_smoother"]}]),
    ]

    # Nav2 after Gazebo: costmaps need /clock and the map->base_footprint chain
    # before they configure, and a costmap that configures without TF sits empty
    # and never recovers.
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="graded",
                              description="graded | binary | risk (risk needs feasibility)"),
        DeclareLaunchArgument("tc_thresh", default_value="0.5",
                              description="binary mode only: 0.5 = B50, 0.3 = B30"),
        DeclareLaunchArgument("feasibility", default_value="",
                              description="fit_feasibility.py --out JSON: measured theta_max "
                                          "(all modes), p_fail (mode risk). Empty = defaults"),
        DeclareLaunchArgument("scene", default_value="S1",
                              description="a scene id from geometry.SCENES"),
        DeclareLaunchArgument("x", default_value="0.0"),
        DeclareLaunchArgument("y", default_value="1.0"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("headless", default_value="false",
                              description="run Gazebo without its GUI"),
        gz, bridge, rsp, spawn, gt_tf, cost_map,
        TimerAction(period=6.0, actions=nav2_nodes),
        TimerAction(period=7.0, actions=[
            Node(package="rviz2", executable="rviz2", output="screen",
                 arguments=["-d", rviz],
                 parameters=[{"use_sim_time": True}],
                 condition=IfCondition(LaunchConfiguration("rviz"))),
        ]),
    ])
