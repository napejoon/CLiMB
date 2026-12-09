#!/usr/bin/env bash
# How much the narrow-ramp result rests on the global costmap's inflation.
#
#   bash run_inflation_sweep.sh                 # R-w90, R-w150 and S1, condition G
#   bash run_inflation_sweep.sh R-w90           # one scene
#   OUT=dir bash run_inflation_sweep.sh         # also keep each plan and costmap
#
# R-w90 (lane A 0.90 m wide) is the one case where G leaves the compliant lane:
# Nav2's inflation along the narrow lane outprices the 12 deg slope. Inflation
# is Nav2 tuning, not regulation, so the result is only worth claiming with
# its range. Each run copies config/nav2_params.yaml with the global costmap's
# inflation_radius and cost_scaling_factor replaced; everything else as in
# run_trials.sh (fresh launch per run, a lost goal tried once more).
set +u
source /opt/ros/jazzy/setup.bash
source ~/ramp_ws/install/setup.bash
[ -n "$OUT" ] && mkdir -p "$OUT"
SCENES=${*:-R-w90 R-w150 S1}
BASE=$(ros2 pkg prefix ramp_sim)/share/ramp_sim/config/nav2_params.yaml
TMP=$(mktemp -d)
RADII="0.30 0.40 0.50 0.70"        # 0.40 is Steve's, 0.50 this sim's
SCALES="2.5 5.0 10.0"              # 2.5 is Steve's, 5.0 this sim's

params() {  # radius scale -> path of a params file
  local f=$TMP/p_$1_$2.yaml
  python3 - "$BASE" "$f" "$1" "$2" <<'PY'
import sys, yaml
src, dst, r, k = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
p = yaml.safe_load(open(src))
infl = p["global_costmap"]["global_costmap"]["ros__parameters"]["inflation_layer"]
infl["inflation_radius"], infl["cost_scaling_factor"] = r, k
yaml.safe_dump(p, open(dst, "w"))
PY
  echo "$f"
}

probe() {  # scene params_file tag
  pkill -9 -f "planner_server|cost_map_node|static_transform_publisher|lifecycle_manager" 2>/dev/null
  sleep 1.5
  read -r sx sy <<< "$(python3 -c "from ramp_sim.geometry import SCENES; print(*SCENES['$1'].start)")"
  setsid ros2 launch ramp_sim plan_only.launch.py scene:=$1 mode:=graded params_file:=$2 \
      x:=$sx y:=$sy > /tmp/sweep_infl.log 2>&1 < /dev/null &
  sleep 8
  timeout 60 ros2 run ramp_sim plan_probe --ros-args -p scene:=$1 -p mode:=graded \
      ${OUT:+-p out:=$OUT/${1}_$3} 2>/dev/null \
      | grep '^RESULT' || echo "RESULT timeout"
}

echo "scene     radius scale  result (G)"
echo "--------------------------------------------------"
for sc in $SCENES; do
  for r in $RADII; do
    for k in $SCALES; do
      f=$(params $r $k)
      out=$(probe $sc $f r${r}_s$k)
      case "$out" in *timeout*|*rejected*|*no-planner*|*BAD*|*map=none*) out=$(probe $sc $f r${r}_s$k);; esac
      printf "%-9s %-6s %-6s %s\n" "$sc" "$r" "$k" "${out#RESULT }"
    done
  done
done
pkill -9 -f "planner_server|cost_map_node|static_transform_publisher|lifecycle_manager" 2>/dev/null
rm -rf "$TMP"
echo "done"
