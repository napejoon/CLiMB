#!/usr/bin/env bash
# Every result in RESULTS.md section 4 again, in one go, keeping what each run
# produced - the plan, the costmap Nav2 planned on, the track the robot drove -
# so every figure can be drawn from Nav2's and Gazebo's own output.
#
#   bash run_all_data.sh [DIR] [PHASES]   # default docs/data, "plans sweeps drives"; ~2 h
#   bash run_all_data.sh "" drives        # the drives only, picking up where they stopped
#
# plans   run_trials.sh        every scene x G / B50 / B30, Nav2 planner only
# sweeps  run_sweep.sh         cost_scale 0.2 .. 1.0, S1, G
#         run_inflation_sweep  inflation radius x scale, R-w90 / R-w150 / S1, G
# drives  run_drive.sh         every scene x G / B50 / B30 in Gazebo, headless; a scene
#                              already in drives.txt with all three is skipped
#
# Run it in the sim's own DDS domain (ROS_DOMAIN_ID=74, LOCALHOST discovery,
# GZ_PARTITION=thesis_sim) - the laptop otherwise shares the robot's graph. It
# takes long enough to outlive a terminal: start it with setsid nohup.
set +u
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=${1:-$HERE/docs/data}
PHASES=${2:-plans sweeps drives}
mkdir -p "$DIR"
cd "$HERE"

case " $PHASES " in *" plans "*)
  OUT=$DIR/plans bash run_trials.sh > "$DIR/planner.txt" 2>&1 ;; esac
case " $PHASES " in *" sweeps "*)
  OUT=$DIR/cost_scale bash run_sweep.sh > "$DIR/cost_scale.txt" 2>&1
  OUT=$DIR/inflation bash run_inflation_sweep.sh > "$DIR/inflation.txt" 2>&1 ;; esac

case " $PHASES " in *" drives "*)
  source /opt/ros/jazzy/setup.bash
  source ~/ramp_ws/install/setup.bash
  touch "$DIR/drives.txt"
  sed -i "/^ALL_DONE/d" "$DIR/drives.txt"
  for sc in $(python3 -c "from ramp_sim.geometry import SCENES; print(*SCENES)"); do
    [ "$(grep -c "^$sc " "$DIR/drives.txt")" -ge 3 ] && continue
    sed -i "/^$sc /d" "$DIR/drives.txt"          # a scene cut off part way is run again whole
    OUT=$DIR/drives bash run_drive.sh "G B50 B30" headless "$sc" 2>&1 \
        | grep -v "^mode\|^---" | sed "s/^/$(printf '%-12s' "$sc") /" >> "$DIR/drives.txt"
  done
  echo "ALL_DONE" >> "$DIR/drives.txt" ;; esac
