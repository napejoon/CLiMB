#!/usr/bin/env python3
"""Gazebo world of the tilt board in thesis/experiments/tilt_board, at one angle.

    python3 -m ramp_sim.tilt_world 14.0 > /tmp/tilt_14.world

Same physics, friction (mu 1.0) and plugins as gen_world.py, so a trial here
runs on the physics every other sim result in RESULTS.md ran on. Geometry as
RAMP_DESIGN_TH.md: 1.50 m flat approach 0.098 m high, then a 2.00 m deck
pivoting at the surface joint (x = 0), both 1.00 m wide with 0.12 m edges.
The handrails are left out: nothing in a straight climb can touch them.

A sim trial measures the SIMULATED robot (robot.urdf: velocity-driven wheels,
no torque limit, 15.5 kg), not Steve. It rehearses the pipeline; its limit is
the model's, not a measurement of the real robot.
"""
import math
import sys

from ramp_sim.gen_world import box

H0, T = 0.098, 0.098            # approach surface height, deck thickness (m)
PLAT_L, DECK_L, W = 1.50, 2.00, 1.00
EDGE_H, EDGE_T = 0.12, 0.018


def tilt_world(angle_deg):
    r = math.radians(angle_deg)
    parts = [box("approach", PLAT_L, W, H0, -PLAT_L / 2, 0.0, H0 / 2, 0.0, "0.80 0.70 0.55 1")]
    # deck: top surface passes through the joint (0, H0); centre half a length up
    # the slope and half a thickness below the surface. SDF pitch is about +y, so
    # nose-up is a negative pitch.
    cx = (DECK_L / 2) * math.cos(r) + (T / 2) * math.sin(r)
    cz = H0 + (DECK_L / 2) * math.sin(r) - (T / 2) * math.cos(r)
    parts.append(box("deck", DECK_L, W, T, cx, 0.0, cz, -r, "0.85 0.62 0.35 1"))
    for k, y in enumerate((-(W / 2 - EDGE_T / 2), W / 2 - EDGE_T / 2)):
        parts.append(box(f"approach_edge_{k}", PLAT_L, EDGE_T, EDGE_H, -PLAT_L / 2, y,
                         H0 + EDGE_H / 2, 0.0, "0.55 0.40 0.25 1"))
        ex = (DECK_L / 2) * math.cos(r) - (EDGE_H / 2) * math.sin(r)
        ez = H0 + (DECK_L / 2) * math.sin(r) + (EDGE_H / 2) * math.cos(r)
        parts.append(box(f"deck_edge_{k}", DECK_L, EDGE_T, EDGE_H, ex, y, ez, -r,
                         "0.55 0.40 0.25 1"))
    body = "\n".join(parts)
    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <world name="tilt_board">
    <physics name="1ms" type="ignored">
      <max_step_size>0.002</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>

    <light type="directional" name="sun">
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <direction>-0.4 0.3 -0.9</direction>
    </light>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>
        </collision>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <material><ambient>0.85 0.85 0.85 1</ambient><diffuse>0.85 0.85 0.85 1</diffuse></material>
        </visual>
      </link>
    </model>

{body}
  </world>
</sdf>
"""


if __name__ == "__main__":
    sys.stdout.write(tilt_world(float(sys.argv[1])))
