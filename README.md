# CLiMB

Code and data for *CLiMB: A Slope Cost from the Accessibility Limit to the Motor Bound for
Autonomous Mobile Robots*, by Tudsuang Wichiensin, Phuwanat Phueakthong, Wanwanut Boongsood
and Nattawat Pinrath
(Suranaree University of Technology). The paper is accepted at ICAIIC 2027. Section, equation,
table and figure numbers below are those of the 7-page camera-ready version.

CLiMB is a slope cost for a Nav2 costmap. A cell's cost grows with the extra force a wheeled robot
needs to climb the cell's slope θ:

```
F(θ) = sin θ + C_rr cos θ
c(θ) = clip((F(θ) - F(θ_free)) / (F(θ_max) - F(θ_free)), 0, 1)
```

θ_free = 4.76° is 1:12, the steepest ramp Thailand's accessibility regulation allows, so a ramp
within this limit costs nothing. θ_max is the steepest slope the robot's motors can climb at
constant speed with their rated torque, F(θ_max) = n τ / (m g r_w); the cost reaches its maximum
there, and steeper cells are lethal. Steps and rough cells are hard limits.

## Contents

| Path | Contents |
|---|---|
| `sim/src/ramp_sim/` | ROS 2 package: the cost layers (`ramp_sim/geometry.py`), the costmap node, the scene generator with its 30 Gazebo worlds, launch files and the simulation's Nav2 parameters |
| `sim/src/ramp_sim/docs/data/` | Results of the simulated scenes: planner and drive tables (CSV) and every plan and costmap. `real/` holds the rerun with the motors' θ_max |
| `sim/tools/` | θ_max from the motors, the real cost grids, NavFn's plans on them, the offline cost comparison, the measures of the real drives, the paper's figures, and tests |
| `thesis/experiments/real_ramps/` | Real robot: hand survey of the two ramps (`ramps_20261207.json`), the force limit (`limit.json`), the scan and the cost grids the robot planned on (`survey_20261207/`), the ten S1 drives from start 1 (`s1_20261209/drives.csv`), the 18 drives from starts 2 to 4 (`starts_20261228/`), the straight climbs (`trials_20261208.csv`), the cost comparison (`compare_20261209/`), its rerun with cost Lf plus two checks (`review_20261210/`), the other starts, errors and costs of the camera-ready version (`review_20261225/`), and NavFn's own choice from each start (`review_20261227/`) |

The folders keep the layout of the authors' working repository, so the scripts find each other and
the data without changes.

## Requirements

The simulation needs Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic 8.15.0 and Nav2 1.3.13. The scripts
in `sim/tools` need Python 3 with numpy, scipy and matplotlib. The ones that read rosbags use ROS 2's
`rosbag2_py` where it is installed and otherwise the pip packages `mcap` and `mcap-ros2-support`.
`real_plan_check.py` needs Nav2.

```bash
git clone https://github.com/napejoon/CLiMB.git
ln -s "$PWD/CLiMB/sim" ~/ramp_ws      # the run scripts source ~/ramp_ws/install/setup.bash
cd ~/ramp_ws && colcon build --symlink-install
```

## Reproducing the paper

Commands run from the repository root unless they `cd`.

### Simulation (Secs. V-A and V-B, Table I, Figs. 2 and 4)

```bash
bash sim/src/ramp_sim/run_all_data.sh                    # writes sim/src/ramp_sim/docs/data, about two hours
python3 sim/tools/paper_figs.py --paper-dir out          # the cost curve of Fig. 2 and an overview like Fig. 1, no run data
python3 sim/tools/paper_figs.py results --paper-dir out  # the S1 pitch of Fig. 4 and plots of the results in Secs. V-A and V-B
```

`paper_figs.py results` stops with an error if a rerun moves a number the paper states. The figures
in the submitted PDF were redrawn from the same data.

### θ_max from the motors (Eq. 3, Table II)

```bash
python3 sim/tools/force_limit.py --torque 6.0 --mass 30.62 --wheel-radius 0.0865 --c-rr 0.0694 --out limit.json
bash sim/tools/real_results.sh thesis/experiments/real_ramps/limit.json   # the 30 scenes again with this θ_max (Table II), about 25 min
```

The first line gives θ_max = 23.46°. `thesis/experiments/real_ramps/limit.json` has the same result
and says where each input comes from.

### Real cost grids and NavFn's plans

```bash
cd thesis/experiments/real_ramps
T=../../../sim/tools
python3 $T/real_costmap.py survey survey_20261207/p1.npz --ramps ramps_20261207.json --out p1_survey.npz
python3 $T/real_costmap.py cost p1_survey.npz --base survey_20261207/floor0_map.yaml --limit limit.json --out grids
```

`grids/cost_G.pgm` and `grids/cost_B50.pgm` come out byte for byte the grids the robot planned on,
which are in `survey_20261207/`. `p1.npz` is the elevation patch `real_costmap.py scan` took from a
60 s scan with the robot standing still. From 7.5 m the scan read both ramps about twice too steep, so
`survey` replaces the heights inside the ramps' box with the surfaces measured by hand. With the scan
bag (see Bags) unzipped in `thesis/experiments/real_ramps`, this gives `p1.npz` byte for byte:

```bash
python3 $T/real_costmap.py scan scan_20261207/ramp_20261207_p1 --base survey_20261207/floor0_map.yaml \
    --pose -2.794 0.291 -3.8 --lidar 0 0 0 --height 0.715 --out p1.npz
```

The bag has no pose, so `--pose` gives the LiDAR's place in the map, read off FAST-LIO before the scan.

`survey_20261207/plans.txt` and the `plan_*.path.csv` files are the 32 plans the robot's own NavFn
made on these grids, from `real_plan_check.py`. That script starts Nav2's map_server and
planner_server on loopback and needs a Nav2 parameter file. The robot used NavFn on 0.1 m cells with
an inflation radius of 0.40 m and a cost scaling factor of 2.5 (Sec. IV-B), and a footprint reaching
0.39 m ahead, 0.15 m behind and 0.25 m to each side. `real_costmap.py params IN.yaml OUT.yaml` adds
`trinary_costmap: false` to the global costmap so the graded costs survive.

### Other costs (Sec. V-C)

```bash
python3 $T/compare_costs.py p1_survey.npz --base survey_20261207/floor0_map.yaml --limit limit.json \
    --ramps ramps_20261207.json --plans survey_20261207/plans.txt --ref survey_20261207 --out cmp
```

This writes `review_20261210/pairs.csv` byte for byte, and `compare.txt` up to its last block. That
block plans from each pose of the real drives: add `--bags` with the ten drive bags, in the order of
the next section, and `compare.txt` matches to the end. `compare_20261209/` is the run before cost Lf
(linear in the angle from 1:12 to θ_max) was added on 10 Dec 2026; the other costs give the same results.
`compare_costs.py selftest` checks the search that repeats NavFn's.

### Other starts, errors and costs (Sec. V-C, Table III)

From the repository root, with the `p1_survey.npz` made above:

```bash
python3 sim/tools/review_sensitivity.py thesis/experiments/real_ramps/p1_survey.npz \
    thesis/experiments/real_ramps sim/src/ramp_sim/docs/data/planner.csv out
```

This writes the four files of `review_20261225/` in about half a minute. They are offline plans, not
new drives. `starts_G.csv` and `starts_B50.csv` give, for every free start cell before the ramps, how
much cheaper the 1:12 ramp is (`margin_m`, in meters of flat floor; negative means the 12° ramp is
cheaper). `sensitivity.csv` repeats this for other payloads, torques, tire grip and errors in the
map's slopes. `scenes.csv` has the route of each of the 30 simulated scenes under costs B50, B30, G,
L, Lf and W, and under G with θ_free at 1:20, 1:10 and 1:8.

### NavFn's own choice (Secs. V-C and VI, last column of Table III)

NavFn does not always take the route its costs make cheaper: it skips a gain that is smaller than 0.707
of a cell's cost, and the skipped gains add up along a route. `navfn_exact.py` is a port of NavFn with
this shortcut. With the ten drive bags of 9 Dec (see Bags) unzipped in the repository root:

```bash
python3 sim/tools/navfn_exact.py thesis/experiments/real_ramps/p1_survey.npz \
    thesis/experiments/real_ramps out s1_drives_20261209/ramp_*
```

This writes the four `navfn_*` files of `review_20261227/` in about a minute. The port takes the same ramp
as the robot's NavFn in the 32 plans of `plans.txt` and in the ten drives. For the attempt whose plan
switched ramps 11 times, it takes the robot's ramp in 34 of 37 plans, and without the shortcut it never
switches. `ramp_shift.py` in the same folder repeats the choice at the new starts with both ramps moved
along the step.

### Real drives from start 1 (Table IV, Fig. 5)

`s1_20261209/drives.csv` has one row per drive. Table IV gives its medians and ranges for start 1, except the
peak pitch, which is the drift-corrected value of `review_20261210/pitch_drift.txt` (see Checks from
the review). `drives.csv` comes from the ten drive bags, given in its order. With the drive bags (see
Bags) unzipped in the repository root:

```bash
R=thesis/experiments/real_ramps
B=s1_drives_20261209
D=$(for n in G_01 B50_02 B50_03 G_04 G_05 B50_06 B50_07 G_08 G_09 B50_10; do echo $B/ramp_20261209_s1_$n; done)
python3 sim/tools/real_s1_fig.py $R/survey_20261207 --ramps $R/ramps_20261207.json --out fig_real_s1.png \
    --drives $D --drives-csv drives.csv \
    --costmaps $B/ramp_20261209_s1_G_01 $B/ramp_20261209_s1_B50_02 --view 1.8 8.7 -1.4 1.6 --size 3.45 3.4
python3 sim/tools/real_s1_fig.py $R/survey_20261207 --ramps $R/ramps_20261207.json --out unused.png \
    --drives $D --pitch fig_real_pitch.png --size 3.45 1.2
```

`drives.csv` comes out byte for byte. The `--costmaps` bags are the first drive under each cost;
Fig. 5 is RViz2 playing these two bags at the first plan. The
scripts read the robot's pose from `/pose`; for bags of another robot, set `CLIMB_POSE_TOPIC` to its
pose topic (PoseWithCovarianceStamped in the map frame).

### Real drives from starts 2 to 4 (Table IV)

A second session on 28 Dec 2026, with the same goal, grids and procedure. In the files, `P1`, `P2` and
`P3b` are starts 2, 3 and 4 of the paper, and `P3` is the first choice of start 4, which was given up
before any counted drive from it.

| File in `starts_20261228/` | Contents |
|---|---|
| `drives.csv` | 18 counted drives and 3 void ones (`_void`) |
| `pitch_drift.txt` | peak pitch of the counted drives with the gyro drift removed, the values of Table IV |
| `plan_starts.csv`, `plan_p3b.csv` | the ramp `navfn_exact.py` predicts from 20 random starts (`pick_starts.py`) and around start 4, written before the robot planned there |
| `s1_plans_*.csv` | the ramp the robot's NavFn took from these starts, planned without driving |
| `margins.txt` | how much cheaper the 1:12 route is in NavFn's own costs, from `margins.py`, and the predictions with the ramps moved |

With `CLiMB_s1_starts_20261228.zip` (see Bags) unzipped in the repository root:

```bash
R=thesis/experiments/real_ramps
for P in P1 P2 P3; do
  python3 sim/tools/real_s1_fig.py $R/survey_20261207 --ramps $R/ramps_20261207.json --out unused.png \
      --drives s1_starts_20261228/starts_$P/ramp_* --drives-csv drives_$P.csv
  python3 sim/tools/pitch_drift.py sim/tools s1_starts_20261228/starts_$P
done
```

This gives every row of `drives.csv` (the published file adds the start and lists the drives in the order
driven) and the values of `pitch_drift.txt`.

### Straight climbs

```bash
python3 sim/tools/climb_pitch.py climbs_20261208/ramp_20261208_climb_* --out trials.csv
python3 sim/tools/ramp_results.py thesis/experiments/real_ramps/trials_20261208.csv --paper-dir out
```

With the climb bags (see Bags) unzipped in the repository root, the first line gives every measured
column of `trials_20261208.csv`. Its `outcome` and `notes` columns were entered by hand. The recording
`A_01_void` stopped 0.4 s after the start, so it has no outcome.

### Checks from the review (10 Dec 2026)

```bash
python3 sim/tools/pitch_drift.py sim/tools s1_drives_20261209 > pitch_drift.txt
python3 sim/tools/switch_check.py sim/tools BAG thesis/experiments/real_ramps/ramps_20261207.json \
    thesis/experiments/real_ramps/survey_20261207 > switches.txt
```

With the drive bags unzipped in the repository root, the first line gives
`review_20261210/pitch_drift.txt`: the peak pitch of each drive, with the gyro drift removed linearly
between the rests before and after it. The second line gives `review_20261210/switches.txt` from a
rehearsal drive under G (`ramp_20261208_s1_G_01`), whose plans switched ramps; that bag is not in the
release.

### Tests

```bash
python3 sim/tools/test_real_s1_drives.py
python3 sim/tools/test_climb_pitch.py
python3 -m pytest sim/tools/test_short_ramp.py
python3 sim/tools/real_costmap.py selftest
python3 sim/tools/compare_costs.py selftest
python3 sim/tools/climb_pitch.py --check
python3 sim/tools/ramp_results.py --check
python3 sim/tools/force_limit.py --check
```

## Bags

The releases [data-20261209](https://github.com/napejoon/CLiMB/releases/tag/data-20261209) and
[data-20261228](https://github.com/napejoon/CLiMB/releases/tag/data-20261228) have the rosbags the
commands above read. Each is a rosbag2 folder (mcap storage, ROS 2 Jazzy).

| File | Recording | Topics |
|---|---|---|
| `CLiMB_s1_drives_20261209.zip` (12 MB) | the ten S1 drives from start 1, 9 Dec 2026 | `/pose`, `/plan`, `/cmd_vel`, `/odom`, `/livox/imu`, `/global_costmap/costmap`, `/tf_static` |
| `CLiMB_s1_starts_20261228.zip` (17 MB, release data-20261228) | the 18 S1 drives from starts 2 to 4 and 3 void ones, 28 Dec 2026 | the same |
| `CLiMB_climbs_20261208.zip` (4 MB) | the ten straight climbs and `A_01_void`, a recording that stopped 0.4 s after the start, 8 Dec 2026 | `/Odometry` (FAST-LIO), `/odom`, `/livox/imu`, `/tf_static` |
| `CLiMB_scan_20261207.zip` (160 MB) | the scan behind `p1.npz`, robot standing still, 7 Dec 2026 | `/livox/lidar`, `/livox/imu`, `/tf_static` |

Each bag holds only these topics of its recording. The messages are the recorded bytes with one
change: the covariance of `/pose`, the robot's pose in the map frame from its own localisation, is set
to zero. No script reads it. The release notes give the SHA-256 of each file.

## Not included

- The other topics of each recording, the full LiDAR scans taken during the drives and the climbs,
  and the point-cloud maps. Ask for the scans or the point clouds in an issue.
- The robot's navigation stack and its parameter files.
- The authors' lab notes, which are in Thai. Comments in the code cite them as `*_TH.md`.

## Use of AI

Most of the code was written with Claude (Anthropic) through Claude Code, as the paper's
acknowledgment states. The authors chose the method and the experiments, built the ramps, took every
physical measurement, and checked the code and the numbers.

## License

MIT, see `LICENSE`.
