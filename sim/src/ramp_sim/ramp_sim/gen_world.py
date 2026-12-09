#!/usr/bin/env python3
"""Write the Gazebo (SDF) world of a scene from the same Scene the cost map uses.

The world and the costmap are generated from one set of numbers in geometry.py,
so the simulated ground and the map the planner reasons over cannot drift apart.
If they were maintained separately, a mismatch would look exactly like a bug in
the cost function.

    python3 -m ramp_sim.gen_world worlds/              # every scene, worlds/<id>.world
    python3 -m ramp_sim.gen_world worlds/ --scene S1
"""
import argparse
import math
import os

from ramp_sim.geometry import (BUILDING_DEPTH, DOOR_WALL_X, EDGE_W, ENTRANCE_LANDING, SCENES,
                               WALL_H, WALL_T, YMAX, YMIN, building_y, entrance_profile, extent,
                               facade_x, lane_profile, scene_of)

T = 0.20   # ramp slab thickness


def slab(x0, z0, dx, dz, t):
    """Length, centre (x, z) and pitch of a slab of thickness t whose top face
    runs from (x0, z0) to (x0 + dx, z0 + dz)."""
    th = math.atan2(dz, dx)
    cx = x0 + dx / 2 + (t / 2) * math.sin(th)
    cz = z0 + dz / 2 - (t / 2) * math.cos(th)
    return math.hypot(dx, dz), cx, cz, -th      # negative pitch raises the +x end


def box(name, sx, sy, sz, x, y, z, pitch=0.0, rgba="0.7 0.7 0.7 1"):
    return f"""    <model name="{name}">
      <static>true</static>
      <pose>{x:.4f} {y:.4f} {z:.4f} 0 {pitch:.6f} 0</pose>
      <link name="link">
        <collision name="c"><geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>
          <surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface>
        </collision>
        <visual name="v"><geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>
          <material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material>
        </visual>
      </link>
    </model>"""


LANE_COLOUR = {"A_gentle": "0.30 0.75 0.35 1",    # green: compliant
               "B_steep": "0.95 0.75 0.20 1",     # amber: climbable, costly
               "C_lethal": "0.85 0.25 0.20 1"}    # red: beyond the limit
GREY, WALL, RED = "0.55 0.60 0.70 1", "0.80 0.78 0.72 1", "0.85 0.25 0.20 1"


def build(scene="S1"):
    sc = scene_of(scene)
    top, xend = extent(sc)[:2]
    parts = []
    for lane in sc.lanes:
        col = LANE_COLOUR.get(lane.name, GREY)
        pieces = lane_profile(lane, sc.h) + [(lane_profile(lane, sc.h)[-1][1], top, sc.h, sc.h)]
        for k, (x0, x1, z0, z1) in enumerate(pieces):
            if x1 - x0 < 0.01:
                continue
            ln, cx, cz, pitch = slab(x0, z0, x1 - x0, z1 - z0, T)
            parts.append(box(f"{lane.name}_{k}", ln, lane.width, T, cx, lane.yc, cz, pitch, col))
            if lane.curb_h > 0:
                # raised edges, curb_h above the surface, both sides
                ln, cx, cz, pitch = slab(x0, z0 + lane.curb_h, x1 - x0, z1 - z0, T + lane.curb_h)
                for side in (-1, 1):
                    yc = lane.yc + side * (lane.width + lane.curb_w) / 2
                    parts.append(box(f"{lane.name}_{k}_edge{side:+d}", ln, lane.curb_w,
                                     T + lane.curb_h, cx, yc, cz, pitch, RED))

    if sc.lanes:
        parts.append(box("landing", xend - top, 8.0, T, (top + xend) / 2, 0.0, sc.h - T / 2, 0.0, GREY))

    if sc.curb:
        cx, cy, depth, width, height = sc.curb
        parts.append(box("curb", depth, width, height, cx, cy, height / 2, 0.0, RED))

    if sc.doors:
        # the wall, in segments between the open doors - running half a metre
        # past the field, so the robot cannot drive round its ends in Gazebo
        # where the planner, bounded by the map, would never go
        gaps = sorted((d.yc - d.width / 2, d.yc + d.width / 2) for d in sc.doors if not d.closed)
        y = YMIN - 0.5
        for k, (g0, g1) in enumerate(gaps + [(YMAX + 0.5, YMAX + 0.5)]):
            if g0 - y > 0.01:
                parts.append(box(f"wall_{k}", WALL_T, g0 - y, WALL_H, DOOR_WALL_X, (y + g0) / 2,
                                 WALL_H / 2, 0.0, WALL))
            y = g1
        for d in sc.doors:
            if d.closed or d.threshold_h <= 0:
                continue
            h, run = d.threshold_h, d.threshold_h / d.threshold_edge
            parts.append(box(f"{d.name}_threshold", WALL_T, d.width, h, DOOR_WALL_X, d.yc, h / 2,
                             0.0, RED))
            # the edges, sloping down to the floor on both sides
            near, far = DOOR_WALL_X - WALL_T / 2 - run, DOOR_WALL_X + WALL_T / 2
            for k, (x0, z0, dz) in enumerate(((near, 0.0, h), (far, h, -h))):
                ln, cx, cz, pitch = slab(x0, z0, run, dz, 0.02)
                parts.append(box(f"{d.name}_edge{k}", ln, d.width, 0.02, cx, d.yc, cz,
                                 pitch, RED))

    if sc.entrances:
        fx = facade_x(sc)
        back = fx + WALL_T + BUILDING_DEPTH
        y0, y1 = building_y(sc)
        parts.append(box("floor", back + WALL_T - fx, y1 - y0, T, (fx + back + WALL_T) / 2,
                         (y0 + y1) / 2, sc.h - T / 2, 0.0, GREY))
        for e in sc.entrances:
            x_land = fx - ENTRANCE_LANDING
            col = LANE_COLOUR["A_gentle"] if e.edge_h > 0 else LANE_COLOUR["B_steep"]
            pieces = entrance_profile(e, sc.h, x_land) + [(x_land, fx, sc.h, sc.h)]
            for k, (x0, x1, z0, z1) in enumerate(pieces):
                ln, cx, cz, pitch = slab(x0, z0, x1 - x0, z1 - z0, T)
                parts.append(box(f"{e.name}_{k}", ln, e.width, T, cx, e.yc, cz, pitch, col))
                if e.edge_h > 0:
                    t = T + e.edge_h
                    ln, cx, cz, pitch = slab(x0, z0 + e.edge_h, x1 - x0, z1 - z0, t)
                    for side in (-1, 1):
                        yc = e.yc + side * (e.width + EDGE_W) / 2
                        parts.append(box(f"{e.name}_{k}_edge{side:+d}", ln, EDGE_W, t, cx, yc, cz,
                                         pitch, RED))
        # front wall in segments between the open doors, then sides and back
        gaps = sorted((e.yc - e.door / 2, e.yc + e.door / 2) for e in sc.entrances if not e.closed)
        y = y0 - WALL_T
        for k, (g0, g1) in enumerate(gaps + [(y1 + WALL_T, y1 + WALL_T)]):
            if g0 - y > 0.01:
                parts.append(box(f"front_{k}", WALL_T, g0 - y, WALL_H, fx + WALL_T / 2,
                                 (y + g0) / 2, WALL_H / 2, 0.0, WALL))
            y = g1
        depth = back + WALL_T - fx
        for k, yc in enumerate((y0 - WALL_T / 2, y1 + WALL_T / 2)):
            parts.append(box(f"side_{k}", depth, WALL_T, WALL_H, fx + depth / 2, yc, WALL_H / 2,
                             0.0, WALL))
        parts.append(box("rear", WALL_T, y1 - y0 + 2 * WALL_T, WALL_H, back + WALL_T / 2,
                         (y0 + y1) / 2, WALL_H / 2, 0.0, WALL))

    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <world name="ramps">
    <physics name="1ms" type="ignored">
      <max_step_size>0.002</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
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

{chr(10).join(parts)}
  </world>
</sdf>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--scene", action="append", help="default: every scene")
    a = ap.parse_args()
    for sid in a.scene or SCENES:
        path = os.path.join(a.out_dir, f"{sid}.world")
        with open(path, "w") as f:
            f.write(build(sid))
        print("wrote", path)


if __name__ == "__main__":
    main()
