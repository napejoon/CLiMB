#!/usr/bin/env bash
# Drive the robot to the landing in Gazebo, once per cost mode, and report
# which ramp it actually climbed.
#
# The planner trials already show which lane gets planned. This shows the robot
# executing it - the part a simulator is actually needed for.
#
#   bash run_drive.sh                   # headless, G and B50, scene S1
#   bash run_drive.sh G gui             # watch one condition in Gazebo + RViz
#   bash run_drive.sh "G B50 B30" headless R-w90
#   OUT=dir bash run_drive.sh ...      # also keep each drive's track and plan
#
# Conditions are G, B50 and B30 as in run_trials.sh; "both" is G and B50, and
# graded / binary still work and mean G / B50.
set +u
source /opt/ros/jazzy/setup.bash
source ~/ramp_ws/install/setup.bash
[ -n "$OUT" ] && mkdir -p "$OUT"

MODES=${1:-both}
GUI=${2:-headless}
SCENE=${3:-S1}
read -r SX SY <<< "$(python3 -c "from ramp_sim.geometry import SCENES; print(*SCENES['$SCENE'].start)")"
[ "$MODES" = "both" ] && MODES="G B50"
cond() {  # label -> "mode tc_thresh"
  case $1 in G|graded) echo "graded 0.5";; B50|binary) echo "binary 0.5";; B30) echo "binary 0.3";;
    R|risk) [ -n "$FEAS" ] || { echo "R needs FEAS=fit.json (measured p_fail)" >&2; exit 1; }
            echo "risk 0.5";;
    *) echo "unknown condition $1" >&2; exit 1;; esac
}

cleanup() {
  pkill -9 -f "gz sim|gz-sim|ruby.*gz|parameter_bridge|planner_server|controller_server|bt_navigator|behavior_server|velocity_smoother|cost_map_node|gt_tf_node|robot_state_publisher|lifecycle_manager|rviz2" 2>/dev/null
  sleep 2
}

# The controller sometimes aborts its first control steps because the map->odom
# transform is one tick (20 ms) older than the robot pose: "Unable to transform
# robot pose into global plan's frame". That is the harness, not a result, so the
# drive is run again (up to twice more) and its line ends "retried=N". 5 of the
# 90 drives on 3 Nov hit it. Each drive's launch log is kept in /tmp.
FLAKE="Unable to transform robot pose into global plan's frame"
echo "mode    lane        max pitch   time    result"
echo "-----------------------------------------------------------"
for LABEL in $MODES; do
  read -r MODE THR <<< "$(cond "$LABEL")"
  LOG=/tmp/drive_${SCENE}_$LABEL.log
  for TRY in 0 1 2; do
    cleanup
    if [ "$GUI" = "gui" ]; then
      setsid ros2 launch ramp_sim demo.launch.py mode:=$MODE tc_thresh:=$THR scene:=$SCENE x:=$SX y:=$SY ${FEAS:+feasibility:=$FEAS} \
          > $LOG 2>&1 < /dev/null &
    else
      setsid ros2 launch ramp_sim demo.launch.py mode:=$MODE tc_thresh:=$THR scene:=$SCENE x:=$SX y:=$SY ${FEAS:+feasibility:=$FEAS} \
          headless:=true rviz:=false > $LOG 2>&1 < /dev/null &
    fi
    sleep 22
    RES=$(timeout 180 ros2 run ramp_sim drive_probe --ros-args \
        -p scene:=$SCENE -p mode:="$LABEL" ${OUT:+-p out:=$OUT/${SCENE}_$LABEL} 2>/dev/null \
        | grep '^DRIVE' | sed "s/^DRIVE //")
    grep -qF "$FLAKE" $LOG || break
    cp $LOG $LOG.try$TRY
  done
  [ $TRY -gt 0 ] && RES="$RES  retried=$TRY"
  grep -qF "$FLAKE" $LOG && RES="$RES  tf-flake"     # still hit it on the last try
  echo "$RES"
done
[ "$GUI" = "gui" ] || cleanup
