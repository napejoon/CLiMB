#!/usr/bin/env bash
# Every condition against every scene, one table, with Nav2's own planner.
#
#   bash run_trials.sh              # every scene in geometry.SCENES
#   bash run_trials.sh S1 D-t13     # just these
#   OUT=dir bash run_trials.sh      # also keep each plan and costmap in dir
#   FEAS=fit.json bash run_trials.sh  # Steve's measured theta_max for every condition,
#                                     # plus R (priced by measured p_fail) - see
#                                     # thesis/experiments/tilt_board/PROTOCOL_TH.md 8
#
# Each run is a fresh launch: two planner_servers alive at once would take the
# lifecycle command meant for one and answer with the other, which looks exactly
# like a cost that did nothing. A goal sent too soon after the planner comes up
# is sometimes lost (RESULTS.md, known limits), so a run that gets no answer is
# tried once more.
set +u
source /opt/ros/jazzy/setup.bash
source ~/ramp_ws/install/setup.bash
[ -n "$OUT" ] && mkdir -p "$OUT"
SCENES=${*:-$(python3 -c "from ramp_sim.geometry import SCENES; print(*SCENES)")}

probe() {  # scene mode thresh label
  pkill -9 -f "planner_server|cost_map_node|static_transform_publisher|lifecycle_manager" 2>/dev/null
  sleep 1.5
  read -r sx sy <<< "$(python3 -c "from ramp_sim.geometry import SCENES; print(*SCENES['$1'].start)")"
  setsid ros2 launch ramp_sim plan_only.launch.py \
      scene:=$1 mode:=$2 tc_thresh:=$3 x:=$sx y:=$sy ${FEAS:+feasibility:=$FEAS} \
      > /tmp/trial.log 2>&1 < /dev/null &
  sleep 8
  # mode and tc_thresh make the probe check the costmap it got is this
  # scene's and this condition's (map=ok), not a leftover planner's
  timeout 60 ros2 run ramp_sim plan_probe --ros-args -p scene:=$1 -p mode:=$2 -p tc_thresh:=$3 \
      ${FEAS:+-p feasibility_json:=$FEAS} \
      ${OUT:+-p out:=$OUT/${1}_$4} 2>/dev/null \
      | grep '^RESULT' || echo "RESULT timeout"
}

run() {  # scene mode thresh label
  local out
  out=$(probe "$1" "$2" "$3" "$4")
  case "$out" in *timeout*|*rejected*|*no-planner*|*BAD*|*map=none*) out=$(probe "$1" "$2" "$3" "$4");; esac
  printf "%-9s %-5s %s\n" "$1" "$4" "${out#RESULT }"
}

echo "scene     cond  result"
echo "--------------------------------------------------"
for sc in $SCENES; do
  run "$sc" graded 0.5 G
  run "$sc" binary 0.5 B50
  run "$sc" binary 0.3 B30
  # R needs a measured p_fail: only a tilt-board fit has one, force_limit.py's file does not
  [ -n "$FEAS" ] && grep -q theta50_deg "$FEAS" && run "$sc" risk 0.5 R
done

pkill -9 -f "planner_server|cost_map_node|static_transform_publisher|lifecycle_manager" 2>/dev/null
echo "done"
