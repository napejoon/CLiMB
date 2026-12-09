#!/usr/bin/env bash
# Sensitivity sweep on how much a slope is worth (guide 9.5), scenario S1, condition G.
#
# The guide sweeps global_planner's cost_factor. Nav2's NavFn hard-codes it as a
# #define, so the equivalent lever is the scale of the slope cost itself - which
# is what cost_scale is (geometry.Params). Reported separately from the main
# table, as 9.4 requires.
set +u
source /opt/ros/jazzy/setup.bash
source ~/ramp_ws/install/setup.bash
# OUT=dir bash run_sweep.sh keeps each plan and costmap in dir
[ -n "$OUT" ] && mkdir -p "$OUT"
echo "scale result"
echo "-------------------------------------------"
for cs in 0.2 0.4 0.6 0.8 1.0; do
  pkill -9 -f "planner_server|cost_map_node|static_transform_publisher|lifecycle_manager" 2>/dev/null
  sleep 1.5
  setsid ros2 launch ramp_sim plan_only.launch.py mode:=graded cost_scale:=$cs x:=0.0 y:=1.0 \
      > /tmp/sweep.log 2>&1 < /dev/null &
  sleep 8
  out=$(timeout 60 ros2 run ramp_sim plan_probe --ros-args \
        -p sx:=0.0 -p sy:=1.0 -p gx:=11.0 -p gy:=1.0 \
        -p mode:=graded -p cost_scale:=$cs ${OUT:+-p out:=$OUT/S1_cs$cs} 2>/dev/null \
        | grep '^RESULT' || echo "RESULT timeout")
  printf "%-5s %s\n" "$cs" "${out#RESULT }"
done
pkill -9 -f "planner_server|cost_map_node|static_transform_publisher|lifecycle_manager" 2>/dev/null
