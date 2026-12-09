#!/usr/bin/env bash
# From Steve's measured force limit to the paper's numbers, in one go.
#
#   python3 sim/tools/force_limit.py --torque T --mass M --c-rr C ... --out limit.json
#   bash sim/tools/real_results.sh limit.json
#   SCENES="S1 S2" bash sim/tools/real_results.sh limit.json      # a quick subset
#   DRIVES="S1 E-D2.5" bash sim/tools/real_results.sh limit.json  # also drive these in Gazebo
#
# 1. run_trials.sh with FEAS = limit.json: every scene under B50, B30 and G with the
#    measured theta_max for all three (~25 min for all 30 scenes)
# 2. paper_figs.py real -> results_real.tex, tab_real.tex in thesis/papers/icaiic2027
#    (PAPER_DIR to put them elsewhere)
#
# The tilt-board fit (fit_feasibility.py, condition R) was dropped on 22 Nov 2026 with the
# learned limit; theta_max now comes from the motors (force_limit.py).
# Everything lands in OUT (default sim/src/ramp_sim/docs/data/real). The sim runs in its
# own DDS domain, never the robot's.
set -eo pipefail
[ $# -ge 1 ] || { sed -n 2,7p "$0"; exit 1; }
LIMIT=$1
HERE=$(cd "$(dirname "$0")" && pwd)
SIM=$(dirname "$HERE")
PKG=$SIM/src/ramp_sim
OUT=${OUT:-$PKG/docs/data/real}
PAPER_DIR=${PAPER_DIR:-$(dirname "$SIM")/thesis/papers/icaiic2027}
mkdir -p "$OUT"
[ "$(realpath "$LIMIT")" = "$(realpath -m "$OUT/limit.json")" ] || cp "$LIMIT" "$OUT/limit.json"
python3 -c "import json; d = json.load(open('$OUT/limit.json')); print('theta_max %.2f deg (%s limit), C_rr %.3f' % (d['theta_max_deg'], d['limit'], d['c_rr']))"

echo "== 1. planner, every condition, measured theta_max"
cp "$PKG/docs/data/planner.txt" "$OUT/planner_default.txt"    # the 3 Nov run, theta_max 18 deg
export ROS_DOMAIN_ID=74 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST GZ_PARTITION=thesis_sim
unset ROS_STATIC_PEERS FASTRTPS_DEFAULT_PROFILES_FILE
(cd "$PKG" && FEAS="$OUT/limit.json" OUT="$OUT/plans" bash run_trials.sh ${SCENES:-}) | tee "$OUT/planner_feas.txt"

if [ -n "${DRIVES:-}" ]; then
  echo "== 1b. Gazebo drives: $DRIVES"
  for sc in $DRIVES; do
    (cd "$PKG" && FEAS="$OUT/limit.json" OUT="$OUT/drives" bash run_drive.sh "G B50 B30" headless "$sc") \
      | grep -v "^mode\|^---" | sed "s/^/$(printf '%-12s' "$sc") /" | tee -a "$OUT/drives_feas.txt"
  done
fi

echo "== 2. paper numbers, table"
python3 "$HERE/paper_figs.py" real "$OUT" --paper-dir "$PAPER_DIR"
