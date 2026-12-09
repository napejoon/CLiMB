#!/usr/bin/env python3
"""Graded slope cost vs the binary cost of Zheng et al. (ROBIO 2023), simulated.

Runs on a laptop. No ROS, no Gazebo, no robot. The thesis contribution lives in
two layers - terrain to cost, and cost to plan - and neither of them needs a
physics simulator. What a simulator adds is a robot executing the plan, which is
a separate claim and one the real robot tests better anyway.

Skipping Gazebo also buys better ground truth, not worse: the ramp slopes here
are exact by construction, where a simulated LiDAR would only estimate them.

  python3 ramp_cost_sim.py                  # writes ramp_cost_sim.png
  python3 ramp_cost_sim.py --show

World, cost function and planner settings follow LastMile_Ramp_GradedCost_Guide.md
sections 4.1, 6.1, 7.1, 8.3 and 9. Deviations are marked DEVIATION in comments.
"""
import argparse
import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, grey_closing, grey_opening, uniform_filter

# --- world (guide 4.1) -----------------------------------------------------
H = 0.30            # platform height (m)
X0 = 2.0            # every ramp starts here
TOP_X0 = 10.0       # shared landing
XEND = 12.0
W = 2.0             # lane width
LANES = [("A_gentle", 3.0, 4.76),    # 1:12, Thai accessibility limit
         ("B_steep", 0.0, 12.0),
         ("C_lethal", -3.0, 20.0)]   # above slope_max -> must be lethal
CURB = (2.15, -6.0, 0.30, 2.0, 0.15)  # cx, cy, depth, width, height

RES = 0.05
XMIN, XMAX = -1.0, 13.0
YMIN, YMAX = -8.0, 5.0


# --- scenes ------------------------------------------------------------------
# Every part of the simulation - the Gazebo world, the cost map, the probes and
# the trial tables - reads its world from one Scene, named by one id. Two parts
# reading two worlds would look exactly like a bug in the cost function.
#
# Numbers for the cases come from the Thai accessibility regulation [1] or the
# robot, never chosen: กฎกระทรวงกำหนดสิ่งอำนวยความสะดวกในอาคารสำหรับผู้พิการหรือ
# ทุพพลภาพ และคนชรา พ.ศ. 2548, as amended by (ฉบับที่ 2) พ.ศ. 2564 - clause numbers
# below are the amended text's. Layout distances (lane spacing, where a wall
# stands, how thick it is) are the field's, as the 3 m lane spacing always was.

COMPLIANT_RUN = 6.0     # [1] 8(5): a 1:12 ramp runs at most 6 m per section
COMPLIANT_LANDING = 1.5  # [1] 8(5): ...with a landing of at least 1.50 m between
WALL_H = 2.0            # a wall, as far as the step veto is concerned
WALL_T = 0.20           # m, layout
DOOR_WALL_X = 5.5       # m, layout: where the wall with the doors stands


@dataclass(frozen=True)
class Lane:
    name: str
    yc: float
    deg: float
    width: float = W            # clear width between the edges
    curb_h: float = 0.0         # raised edge on both sides, above the ramp surface
    curb_w: float = 0.10        # m, layout
    max_run: float = 0.0        # split into sections of at most this, 0 = one run


@dataclass(frozen=True)
class Door:
    name: str
    yc: float
    width: float                # clear width
    threshold_h: float = 0.0
    threshold_edge: float = 0.0  # rise:run of the threshold's edges, e.g. 0.5 = 1:2
    closed: bool = False


@dataclass(frozen=True)
class Entrance:
    """A way into a building whose floor stands at Scene.h: a ramp from the
    ground up to a landing, and a door through the front wall behind it."""
    name: str
    yc: float
    deg: float                  # the ramp
    width: float = 1.50         # ramp and landing clear width, [1] 8(3)
    edge_h: float = 0.0         # raised edges on both sides, [1] 8(6)
    door: float = 0.90          # door clear width, [1] 2548 ข้อ 18(3)
    closed: bool = False
    max_run: float = 0.0        # split into sections of at most this, 0 = one run


@dataclass(frozen=True)
class Scene:
    sid: str
    desc: str
    lanes: tuple = ()
    h: float = H                # landing height every lane climbs to
    curb: tuple = ()            # cx, cy, depth, width, height, or empty
    doors: tuple = ()           # a wall at DOOR_WALL_X with these openings
    entrances: tuple = ()       # a building, floor at h, entered through these
    start: tuple = (0.0, 1.0)
    goal: tuple = ()            # default: 1 m short of the field's far end, on start's y
    source: str = ""


def lane_profile(lane, h):
    """(x0, x1, z0, z1) pieces of one lane from X0 up to height h: ramp
    sections, and the landings between them when the lane is split."""
    run = h / math.tan(math.radians(lane.deg))
    n = max(1, math.ceil(run / lane.max_run - 1e-9)) if lane.max_run > 0 else 1
    pieces, x, z = [], X0, 0.0
    for k in range(n):
        dx, dz = run / n, h / n
        pieces.append((x, x + dx, z, z + dz))
        x, z = x + dx, z + dz
        if k < n - 1:
            pieces.append((x, x + COMPLIANT_LANDING, z, z))
            x += COMPLIANT_LANDING
    return pieces


ENTRANCE_LANDING = 1.5  # [1] 8(4) space before a ramp, 18(4) before a door: >= 1.50 m
BUILDING_DEPTH = 5.0    # m, layout: floor behind the front wall
BUILDING_MARGIN = 3.0   # m, layout: front wall past the outermost entrance
EDGE_W = 0.10           # m, layout: width of a raised edge


def entrance_length(e, h):
    """Ground covered by an entrance's ramp: its runs and the landings between
    them ([1] 8(5)), not the landing at the door."""
    run = h / math.tan(math.radians(e.deg))
    n = max(1, math.ceil(run / e.max_run - 1e-9)) if e.max_run > 0 else 1
    return run + (n - 1) * COMPLIANT_LANDING


def entrance_profile(e, h, x_land):
    """(x0, x1, z0, z1) pieces of an entrance's ramp, ending at x_land."""
    run = h / math.tan(math.radians(e.deg))
    n = max(1, math.ceil(run / e.max_run - 1e-9)) if e.max_run > 0 else 1
    pieces, x, z = [], x_land - entrance_length(e, h), 0.0
    for k in range(n):
        pieces.append((x, x + run / n, z, z + h / n))
        x, z = x + run / n, z + h / n
        if k < n - 1:
            pieces.append((x, x + COMPLIANT_LANDING, z, z))
            x += COMPLIANT_LANDING
    return pieces


def facade_x(scene):
    """x of the front wall's outer face: the longest ramp, from X0, then its
    landing."""
    length = max(entrance_length(e, scene.h) for e in scene.entrances)
    return round(X0 + length + ENTRANCE_LANDING, 2)


def building_y(scene):
    ys = [e.yc for e in scene.entrances]
    return min(ys) - BUILDING_MARGIN, max(ys) + BUILDING_MARGIN


def extent(scene):
    """top_x0, xend, xmin, xmax, ymin, ymax of a scene's field."""
    if scene.entrances:
        back = facade_x(scene) + WALL_T + BUILDING_DEPTH + WALL_T
        y0, y1 = building_y(scene)
        return back, back, XMIN, back + 1.5, y0 - 2.0, y1 + 2.0
    top = TOP_X0
    for lane in scene.lanes:
        top = max(top, math.ceil(lane_profile(lane, scene.h)[-1][1] + 0.5))
    xend = top + (XEND - TOP_X0)
    return top, xend, XMIN, xend + (XMAX - XEND), YMIN, YMAX


def goal_of(scene):
    if scene.goal:
        return scene.goal
    if scene.entrances:      # 3 m inside the front wall, on start's y
        return (facade_x(scene) + WALL_T + 3.0, scene.start[1])
    return (extent(scene)[1] - 1.0, scene.start[1])


# Lane A is the compliant ramp, so it has the raised edges [1] 8(6) requires on
# a side with no wall: 10 cm above its surface. Without them (until 31 Oct
# 2026) the route stepped onto it from the side at its foot, where the drop was
# still under step_max, and the robot met 7.5 deg on a 4.76 deg ramp. Lanes B
# and C break the regulation anyway and keep their bare drop-offs.
LANE_A_EDGE = 0.10      # [1] 8(6): not less than 10 cm


def lane_a(deg=4.76, **kw):
    return Lane("A_gentle", 3.0, deg, curb_h=LANE_A_EDGE, **kw)


A, B, C = (lane_a(), Lane("B_steep", 0.0, 12.0),
           Lane("C_lethal", -3.0, 20.0))
RAMPS = (A, B, C)
DOOR1 = Door("door1", 1.0, 0.90)            # [1] 2548 ข้อ 18(3): 900 mm
DOOR2 = Door("door2", -3.0, 0.90)           # the way round, always open
REG = "กฎกระทรวงฯ 2548 แก้ไข 2564"
ENTRANCE_F = Entrance("F_steep", 1.0, 12.0)
ENTRANCE_SRC = (" ข้อ 8(3) ทางลาดกว้าง 1.50 m · 8(4)/18(4) ชานพัก 1.50 m · 8(5)(6) R 1:12 ขอบยก 10 cm"
                " · 18(3) 2548 ประตู 0.90 m · F 12° คือมุมทดสอบของเลน B (ไม่ได้มาจากกฎหมาย)")


def entrance_r(yc, closed=False):
    return Entrance("R_ramp", yc, 4.76, edge_h=LANE_A_EDGE, closed=closed,
                    max_run=COMPLIANT_RUN)

SCENES = {s.sid: s for s in (
    # the original four (guide 9.2)
    Scene("S1", "ทางอ้อมชันน้อย vs ทางลัดชันมาก", RAMPS, curb=CURB),
    Scene("S2", "เหลือแต่ทางชัน (ลบเลน A)", (B, C), curb=CURB),
    Scene("S3", "ทางลาดเกินขีดจำกัดอยู่ข้างหน้า", RAMPS, curb=CURB, start=(0.0, -3.0)),
    Scene("S4", "ขอบทางอยู่ข้างหน้า", RAMPS, curb=CURB, start=(0.0, -6.0), goal=(4.0, -6.0)),
    # ramps: one thing changed from S1 at a time
    Scene("R-ang10", "เลน A ชัน 1:10 (5.71°)",
          (lane_a(math.degrees(math.atan(1 / 10))), B, C), curb=CURB,
          source=REG + " ข้อ 16(6): พื้นลาดระหว่างทางเดินกับถนน ไม่เกิน 1:10"),
    Scene("R-h50", "ชานพักสูง 0.50 m: เลน A 1:12 ยาว 6.0 m ช่วงเดียว",
          (lane_a(max_run=COMPLIANT_RUN), B, C), h=0.50, curb=CURB,
          source=REG + " ข้อ 8(5): ยาวช่วงละไม่เกิน 6 m"),
    Scene("R-h100", "ชานพักสูง 1.00 m: เลน A 1:12 สองช่วง ช่วงละ 6 m + ชานพัก 1.50 m",
          (lane_a(max_run=COMPLIANT_RUN), B, C), h=1.00, curb=CURB,
          source=REG + " ข้อ 8(5): ช่วงละไม่เกิน 6 m คั่นด้วยชานพักไม่น้อยกว่า 1.50 m"),
    Scene("R-w150", "เลน A กว้าง 1.50 m",
          (lane_a(width=1.50), B, C), curb=CURB,
          source=REG + " ข้อ 8(3): ทางลาดสองทางสวนกัน กว้างสุทธิไม่น้อยกว่า 1.50 m"),
    Scene("R-w90", "เลน A กว้าง 0.90 m",
          (lane_a(width=0.90), B, C), curb=CURB,
          source=REG + " ข้อ 8(3): กว้างสุทธิไม่น้อยกว่า 90 cm · ข้อ 8(6): ขอบยกไม่น้อยกว่า 10 cm"),
    Scene("R-n2", "สองทางเลือก (ลบเลน C)", (A, B), curb=CURB),
    # doors: a wall across the field; door 1 on the straight line, door 2 the
    # way round. One thing changed on door 1 at a time.
    Scene("D0", "ประตู 1 กว้าง 0.90 m ไม่มีธรณี", doors=(DOOR1, DOOR2),
          source="กฎกระทรวงฯ 2548 ข้อ 18(3): ช่องประตูกว้างสุทธิไม่น้อยกว่า 900 mm"),
    Scene("D-w86", "ประตู 1 กว้าง 0.86 m",
          doors=(Door("door1", 1.0, 0.86), DOOR2),
          source=REG + " ข้อ 18(3): ไม่น้อยกว่า 86 cm"),
    Scene("D-t13", "ประตู 1 มีธรณี 13 mm ขอบ 1:2",
          doors=(Door("door1", 1.0, 0.90, 0.013, 0.5), DOOR2),
          source=REG + " ข้อ 18(2): ไม่เกิน 1.3 cm ขอบลาดไม่เกิน 1:2"),
    Scene("D-t20", "ประตู 1 มีธรณี 20 mm ขอบ 45°",
          doors=(Door("door1", 1.0, 0.90, 0.020, 1.0), DOOR2),
          source="กฎกระทรวงฯ 2548 ข้อ 18(2): ไม่เกิน 20 mm ขอบลาดเอียงไม่เกิน 45°"),
    Scene("D-closed", "ประตู 1 ปิด", doors=(Door("door1", 1.0, 0.90, closed=True), DOOR2)),
    # RQ2: one building, two entrances. F is straight ahead up a 12 deg ramp
    # (lane B's test angle from RQ1); R is D m to the side up a 1:12 ramp with
    # its edges. Start outside, goal 3 m inside. D sweeps how far the compliant
    # entrance may be before graded takes the steep one.
    *(Scene(f"E-D{d}", f"ทางเข้า R (1:12) ห่างไปด้านข้าง {d} m",
            entrances=(ENTRANCE_F, entrance_r(1.0 + d)), source=REG + ENTRANCE_SRC)
      for d in (2, 2.5, 3, 6, 9, 12, 15)),
    # ...and higher floors, where the steep ramp is longer: 0.50 m is the most
    # one 1:12 run may climb, 1.00 m takes two runs and a landing ([1] 8(5))
    *(Scene(f"E-h{int(h * 100)}-D{d}", f"พื้นสูง {h:.2f} m · ทางเข้า R ห่าง {d} m",
            entrances=(ENTRANCE_F, entrance_r(1.0 + d)), h=h,
            source=REG + ENTRANCE_SRC + " · ความสูงพื้น: ข้อ 8(5)")
      for h, ds in ((0.50, (3, 4)), (1.00, (3, 4.5, 6, 9))) for d in ds),
    Scene("E-closed", "ทางเข้า R ปิด เหลือแต่ F (12°)",
          entrances=(ENTRANCE_F, entrance_r(4.0, closed=True)), source=REG + ENTRANCE_SRC),
    Scene("E-110", "ทางเข้า F เป็น 1:10 (5.71°) R ห่าง 3 m",
          entrances=(Entrance("F_steep", 1.0, math.degrees(math.atan(1 / 10))), entrance_r(4.0)),
          source=REG + ENTRANCE_SRC + " · F: ข้อ 16(6) ไม่เกิน 1:10"),
)}


def scene_of(scene):
    return SCENES[scene] if isinstance(scene, str) else scene


# --- cost (guide 7.1, ramp_cost.h) ----------------------------------------
class Params:
    step_max = 0.10          # m
    slope_max = 0.3142       # rad, 18 deg
    rough_max = 0.05         # m
    step_free = 0.05         # m, above what a 3x3 window reads on an 18 deg slope
    slope_free = 0.0831      # rad, 4.76 deg = 1:12
    rough_free = 0.01        # m
    # ponytail: textbook rolling resistance for small wheels on concrete, not
    # measured. Measure it on Steve (pull force on flat floor / weight).
    c_rr = 0.02
    # Binary baseline only: paper Eq. (1). The paper gives no values; these
    # were fixed before the trials, slope largest. Its source, Chilian &
    # Hirschmueller (IROS 2009) Fig. 3, uses 0.25 / 0.5 / 0.25.
    k_h, k_s, k_r = 0.3, 0.5, 0.2
    tc_thresh = 0.5
    # Graded only: how much of the 1..99 range the slope may use. Not a
    # criterion weight - it is the detour-vs-slope lever NavFn does not expose
    # (COST_FACTOR is a #define there). 1.0 everywhere except the sweep.
    cost_scale = 1.0
    # Risk mode only: p_fail(theta) from the tilt-board fit (deg). None until
    # there is data - from_fit() fills them, nothing here makes them up.
    fail_theta50_deg = None
    fail_s_deg = None

    @classmethod
    def from_fit(cls, path, c_rr=None):
        """Params with Steve's measured limits, from fit_feasibility.py --out.

        slope_max becomes theta_max from the tilt-board trials for EVERY
        condition: it is the robot's capability, not part of one cost function,
        so graded and binary keep differing only in grading vs thresholding.
        A censored fit (no failure inside the trials) gives only a lower bound
        and is refused - the 18 deg default would then be a guess in disguise."""
        import json
        with open(path, encoding="utf-8") as f:
            fit = json.load(f)
        if fit.get("censored") or "theta_max_deg" not in fit:
            raise ValueError("%s is censored: theta_max is only a lower bound "
                             "(%.2f deg), not a measured limit" %
                             (path, fit.get("theta_max_lower_bound_deg", float("nan"))))
        p = cls()
        p.slope_max = math.radians(fit["theta_max_deg"])
        if p.slope_max <= p.slope_free:
            raise ValueError("measured theta_max %.2f deg is not above 1:12 (4.76 deg)"
                             % fit["theta_max_deg"])
        if "theta50_deg" in fit:        # tilt-board fit; force_limit.py gives theta_max only (no R)
            p.fail_theta50_deg = fit["theta50_deg"]["median"]
            p.fail_s_deg = fit["s_deg"]["median"]
        if c_rr is None:
            c_rr = fit.get("c_rr")          # measured with the fit (--c-rr), if it was
        if c_rr is not None:
            p.c_rr = float(c_rr)
        return p


def binary_occ(h, s, r, p):
    """Paper Eq. (1) exactly, then thresholded. 0 or 100."""
    veto = (h >= p.step_max) | (s >= p.slope_max) | (r >= p.rough_max)
    tc = p.k_h * h / p.step_max + p.k_s * s / p.slope_max + p.k_r * r / p.rough_max
    return np.where(veto, 100.0, np.where(tc > p.tc_thresh, 100.0, 0.0))


def climb_force(s, c_rr):
    """Force to drive up slope s (rad), per unit weight m*g: sin s + C_rr cos s."""
    return np.sin(s) + c_rr * np.cos(s)


def slope_cost01(s, p):
    """0 at slope_free, 1 at slope_max, in proportion to the extra force the
    robot needs over a 1:12 ramp. m*g cancels, so the robot's mass is not needed."""
    f_free = climb_force(p.slope_free, p.c_rr)
    f_max = climb_force(p.slope_max, p.c_rr)
    return np.clip((climb_force(s, p.c_rr) - f_free) / (f_max - f_free), 0.0, 1.0)


def graded_occ(h, s, r, p):
    """This thesis. 0 free, 1..99 graded, 100 lethal.

    Slope is priced by climbing force; step and roughness only veto, so no
    weights are needed (RQ1 is slope only)."""
    veto = (h >= p.step_max) | (s >= p.slope_max) | (r >= p.rough_max)
    c = p.cost_scale * slope_cost01(s, p)
    graded = np.where(c <= 0.0, 0.0, 1.0 + np.round(98.0 * c))
    return np.where(veto, 100.0, graded)


# A bump or a dip narrower than the robot - a door threshold, a curb, a gap
# between two ramps - is a step, and steps only veto: the robot spans it.
# Without this, a door threshold's edges - smoothed over 5x5 cells - priced as a
# ramp, 8 to 82 on bars of 3 to 7 cm. A change of level is a slope however short
# it is. Until 3 Dec 2026 every slope shorter than the robot was dropped (a grey
# opening of the slope map), which erased a 65 mm ramp at 12 deg (0.31 m) along
# with the thresholds: G priced it 0, like the floor. So the price reads the
# slope of the floor with bumps and dips narrower than the robot removed - a grey
# opening, then a closing, of the elevation over the robot's length (the Nav2
# footprint, config/nav2_params.yaml) - capped at the raw slope, because removing
# a curb beside a drop or filling a gap between two ramps can steepen the floor
# next to it. The veto still reads the raw slope.
GRADE_MIN_LEN = 0.508


def grade_slope(Z, slope):
    """The slope G and risk price: `slope` with bumps and dips narrower than
    GRADE_MIN_LEN taken out, never more than `slope`."""
    k = int(math.ceil(GRADE_MIN_LEN / RES)) | 1
    floor = grey_closing(grey_opening(Z, size=(k, k), mode="nearest"),
                         size=(k, k), mode="nearest")
    return np.minimum(slope, slope_of(floor))


def risk_occ(h, s, r, p):
    """Comparison condition R: price a slope by the measured chance of failing
    to climb it, p_fail = 1 / (1 + exp(-(theta - theta50) / s)), same veto as G.

    It exists to be compared, not adopted. Real sigmoids are steep, so every
    slope well below theta50 costs about 0 - 4.76 deg and 12 deg the same - and
    the planner takes the shorter, steeper way, like binary at theta50.
    PROTOCOL_TH.md 8.3 in thesis/experiments/tilt_board."""
    if p.fail_theta50_deg is None or p.fail_s_deg is None:
        raise ValueError("risk mode needs Params.from_fit(): no p_fail without trials")
    z = (np.degrees(s) - p.fail_theta50_deg) / p.fail_s_deg
    pf = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
    veto = (h >= p.step_max) | (s >= p.slope_max) | (r >= p.rough_max)
    graded = np.where(pf < 0.005, 0.0, 1.0 + np.round(98.0 * np.minimum(pf, 1.0)))
    return np.where(veto, 100.0, np.minimum(graded, 99.0))


def occupancy(mode, slope, step, rough, grade, p):
    """The cost map of a terrain under one condition, 0..100. The layers are
    terrain_layers' four; binary reads the raw slope, graded and risk price grade."""
    if mode == "binary":
        return binary_occ(step, slope, rough, p)
    if mode == "risk":
        priced = risk_occ(step, grade, rough, p)
    elif mode == "graded":
        priced = graded_occ(step, grade, rough, p)
    else:
        raise ValueError("mode must be graded, binary or risk, got %r" % mode)
    veto = (step >= p.step_max) | (slope >= p.slope_max) | (rough >= p.rough_max)
    return np.where(veto, 100.0, priced)


def occ_to_cost(v):
    """0->0, 1..99->1..252, 100->254. Never 253: planners read that as
    'the robot is already in collision'."""
    out = np.where(v >= 100, 254, 1 + (v - 1) * 251 // 98)
    return np.where(v <= 0, 0, out).astype(np.int32)


# --- terrain ---------------------------------------------------------------
def build_elevation(scene="S1"):
    """Exact elevation of a scene. Each lane ramps up from X0 - in sections
    with landings between when it is split - then runs flat to the shared
    landing; the gaps between lanes stay at ground level, which is what gives
    the ramps the side drop-offs the step layer has to catch. A raised edge, if
    the lane has one, stands curb_h above the ramp surface on both sides. A wall
    stands across the field at DOOR_WALL_X with the scene's doors in it."""
    sc = scene_of(scene)
    top, xend, xmin, xmax, ymin, ymax = extent(sc)
    xs = np.arange(xmin, xmax, RES)
    ys = np.arange(ymin, ymax, RES)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)

    for lane in sc.lanes:
        surface = np.zeros_like(X)
        span = np.zeros_like(X, dtype=bool)
        for x0, x1, z0, z1 in lane_profile(lane, sc.h):
            on = (X >= x0) & (X <= x1)
            surface[on] = z0 + (X[on] - x0) * (z1 - z0) / (x1 - x0)
            span |= on
        on_deck = (X > lane_profile(lane, sc.h)[-1][1]) & (X < top)
        surface[on_deck] = sc.h
        span |= on_deck
        clear = span & (np.abs(Y - lane.yc) <= lane.width / 2)
        Z[clear] = surface[clear]
        if lane.curb_h > 0:
            edge = span & (np.abs(Y - lane.yc) > lane.width / 2) & \
                (np.abs(Y - lane.yc) <= lane.width / 2 + lane.curb_w)
            Z[edge] = surface[edge] + lane.curb_h

    if sc.curb:
        cx, cy, depth, width, height = sc.curb
        curb = (np.abs(X - cx) <= depth / 2) & (np.abs(Y - cy) <= width / 2)
        Z[curb] = height

    if sc.lanes:
        landing = (X >= top) & (X <= xend) & (np.abs(Y) <= 4.0)
        Z[landing] = sc.h

    if sc.doors:
        wall = np.abs(X - DOOR_WALL_X) <= WALL_T / 2
        for d in sc.doors:
            if d.closed:
                continue
            gap = np.abs(Y - d.yc) <= d.width / 2
            wall &= ~gap
            if d.threshold_h > 0:
                # flat across the wall's thickness, edges at threshold_edge
                run = d.threshold_h / d.threshold_edge
                dist = np.maximum(np.abs(X - DOOR_WALL_X) - WALL_T / 2, 0.0)
                bump = np.clip(d.threshold_h - dist * d.threshold_edge, 0.0, None)
                on = gap & (np.abs(X - DOOR_WALL_X) <= WALL_T / 2 + run)
                Z[on] = np.maximum(Z[on], bump[on])
        Z[wall] = WALL_H

    if sc.entrances:
        fx = facade_x(sc)
        back = fx + WALL_T + BUILDING_DEPTH
        y0, y1 = building_y(sc)
        inside = (X >= fx) & (X <= back + WALL_T) & (Y >= y0) & (Y <= y1)
        Z[inside] = sc.h
        for e in sc.entrances:
            x_land = fx - ENTRANCE_LANDING
            along = (X >= x_land - entrance_length(e, sc.h)) & (X < fx)
            surface = np.full_like(X, sc.h)
            for x0, x1, z0, z1 in entrance_profile(e, sc.h, x_land):
                on = (X >= x0) & (X < x1)
                surface[on] = z0 + (X[on] - x0) * (z1 - z0) / (x1 - x0)
            clear = along & (np.abs(Y - e.yc) <= e.width / 2)
            Z[clear] = surface[clear]
            if e.edge_h > 0:
                edge = along & (np.abs(Y - e.yc) > e.width / 2) & \
                    (np.abs(Y - e.yc) <= e.width / 2 + EDGE_W)
                Z[edge] = surface[edge] + e.edge_h
        # front wall with its doors, side walls, back wall
        front = (X >= fx) & (X <= fx + WALL_T) & (Y >= y0 - WALL_T) & (Y <= y1 + WALL_T)
        for e in sc.entrances:
            if not e.closed:
                front &= ~(np.abs(Y - e.yc) <= e.door / 2)
        sides = (X >= fx) & (X <= back + WALL_T) & \
            (((Y >= y0 - WALL_T) & (Y < y0)) | ((Y > y1) & (Y <= y1 + WALL_T)))
        rear = (X > back) & (X <= back + WALL_T) & (Y >= y0 - WALL_T) & (Y <= y1 + WALL_T)
        Z[front | sides | rear] = WALL_H
    return X, Y, Z


def slope_of(Z):
    """Slope (rad) from the gradient of the 5x5-smoothed elevation."""
    gy, gx = np.gradient(uniform_filter(Z, size=5, mode="nearest"), RES)
    return np.arctan(np.hypot(gx, gy))                  # = acos(n_z)


def terrain_layers(Z):
    """slope, step, roughness as defined in guide 6.1, and grade - the slope
    the graded cost prices (grade_slope).

    DEVIATION: the guide gets normals from grid_map's NormalVectorsFilter over a
    0.15 m radius; here they come from the gradient of the 5x5-smoothed
    elevation, which spans 0.25 m. Same quantity, coarser support - it slightly
    smooths the slope discontinuity at the top and bottom of each ramp and
    changes nothing in the middle, where the lane decision is made.
    """
    slope = slope_of(Z)
    step = (uniform_filter(Z, 3, mode="nearest") * 0)   # placeholder, filled below
    # max - min over a 3x3 window
    pad = np.pad(Z, 1, mode="edge")
    win = np.stack([pad[i:i + Z.shape[0], j:j + Z.shape[1]]
                    for i in range(3) for j in range(3)])
    step = win.max(0) - win.min(0)
    rough = np.abs(Z - uniform_filter(Z, size=5, mode="nearest"))
    return slope, step, rough, grade_slope(Z, slope)


# --- costmap ---------------------------------------------------------------
ROBOT_R = 0.25          # Jackal half-width, guide 8.2 footprint
INFLATION_R = 0.50
COST_SCALE = 5.0


def inflate(cost):
    """costmap_2d-style inflation. Without it the planner hugs lethal edges and
    both conditions look better than they are."""
    lethal = cost >= 254
    d = distance_transform_edt(~lethal) * RES
    out = cost.copy()
    out[d <= ROBOT_R] = 254
    band = (d > ROBOT_R) & (d < INFLATION_R)
    decay = 252 * np.exp(-COST_SCALE * (d[band] - ROBOT_R))
    out[band] = np.maximum(out[band], decay.astype(np.int32))
    return out


# --- planner (guide 8.3) ---------------------------------------------------
NEUTRAL_COST = 50
COST_FACTOR = 0.80      # 252*0.80 + 50 = 251.6, no saturation


def plan(cost, start_rc, goal_rc, cost_factor=COST_FACTOR):
    """8-connected Dijkstra with the step cost global_planner uses:
        step = c * cost_factor + neutral_cost
    Same planner for both conditions, so the comparison isolates the costmap."""
    import heapq
    h, w = cost.shape
    step = cost * cost_factor + NEUTRAL_COST
    blocked = cost >= 254
    INF = float("inf")
    dist = np.full((h, w), INF)
    prev = np.full((h, w, 2), -1, dtype=np.int32)
    sr, sc = start_rc
    if blocked[sr, sc]:
        return None, INF
    dist[sr, sc] = 0.0
    pq = [(0.0, sr, sc)]
    nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    while pq:
        d, r, c = heapq.heappop(pq)
        if d > dist[r, c]:
            continue
        if (r, c) == goal_rc:
            break
        for dr, dc, k in nbrs:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w) or blocked[nr, nc]:
                continue
            nd = d + k * step[nr, nc]
            if nd < dist[nr, nc]:
                dist[nr, nc] = nd
                prev[nr, nc] = (r, c)
                heapq.heappush(pq, (nd, nr, nc))
    if not np.isfinite(dist[goal_rc]):
        return None, INF
    path, cur = [], goal_rc
    while cur != (-1, -1) and cur != start_rc:
        path.append(cur)
        cur = tuple(prev[cur])
        if cur == (-1, -1):
            return None, INF
    path.append(start_rc)
    return path[::-1], dist[goal_rc]


def world_to_rc(x, y, scene="S1"):
    _, _, xmin, _, ymin, _ = extent(scene_of(scene))
    return int(round((y - ymin) / RES)), int(round((x - xmin) / RES))


def route_of(scene, pts):
    """Which lane or door a route used, from its (x, y) points: lanes are read
    where the route crosses the ramps (guide 9.6), doors where it crosses the
    wall."""
    sc = scene_of(scene)
    for x, y in pts:
        if sc.lanes and X0 + 0.3 <= x <= X0 + 1.3:
            for lane in sc.lanes:
                if abs(y - lane.yc) <= lane.width / 2:
                    return lane.name
            return "between-lanes"
        if sc.doors and abs(x - DOOR_WALL_X) <= WALL_T / 2:
            for d in sc.doors:
                if not d.closed and abs(y - d.yc) <= d.width / 2:
                    return d.name
            return "through-wall"
        if sc.entrances and facade_x(sc) <= x <= facade_x(sc) + WALL_T:
            for e in sc.entrances:
                if not e.closed and abs(y - e.yc) <= e.door / 2:
                    return e.name
            return "through-wall"
    return "-"


def lane_of(path, Yg, scene="S1"):
    xs = np.arange(*extent(scene_of(scene))[2:4], RES)
    return route_of(scene, [(xs[c], Yg[r, c]) for r, c in path])


def path_stats(path, Zg, Yg, scene="S1"):
    _, _, xmin, xmax, ymin, ymax = extent(scene_of(scene))
    xs = np.arange(xmin, xmax, RES)
    ys = np.arange(ymin, ymax, RES)
    pts = np.array([(xs[c], ys[r], Zg[r, c]) for r, c in path])
    seg = np.diff(pts, axis=0)
    length2d = np.hypot(seg[:, 0], seg[:, 1]).sum()
    run = np.hypot(seg[:, 0], seg[:, 1])
    pitch = np.degrees(np.arctan2(np.abs(seg[:, 2]), np.maximum(run, 1e-9)))
    return length2d, pitch.max(), lane_of(path, Yg, scene)


CONDITIONS = [("B50", "binary", 0.5), ("B30", "binary", 0.3), ("G", "graded", None)]


def costmap_for(cond_mode, tc_thresh, slope, step, rough, grade):
    p = Params()
    if tc_thresh is not None:
        p.tc_thresh = tc_thresh
    return inflate(occ_to_cost(occupancy(cond_mode, slope, step, rough, grade, p)))


def run_all(sids=("S1", "S2", "S3", "S4")):
    rows = []
    cache = {}
    for sid in sids:
        sc = SCENES[sid]
        X, Y, Z = build_elevation(sc)
        cache[sid] = (X, Y, Z) + terrain_layers(Z)
        X, Y, Z, slope, step, rough, grade = cache[sid]
        for cid, mode, thr in CONDITIONS:
            cm = costmap_for(mode, thr, slope, step, rough, grade)
            path, total = plan(cm, world_to_rc(*sc.start, sc), world_to_rc(*goal_of(sc), sc))
            if path is None:
                rows.append((sid, cid, "NO PATH", float("nan"), float("nan"), "-"))
            else:
                ln, mx, lane = path_stats(path, Z, Y, sc)
                rows.append((sid, cid, "ok", ln, mx, lane))
    return rows, cache


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--out", default="ramp_cost_sim.png")
    args = ap.parse_args()

    rows, cache = run_all()
    print("%-4s %-5s %-8s %9s %11s  %s" %
          ("ฉาก", "cost", "ผล", "ระยะ(m)", "ชันสุด(org)", "เลนที่เลือก"))
    for sid, cid, ok, ln, mx, lane in rows:
        if ok != "ok":
            print("%-4s %-5s %-8s %9s %11s  %s" % (sid, cid, ok, "-", "-", "-"))
        else:
            print("%-4s %-5s %-8s %9.2f %11.1f  %s" % (sid, cid, ok, ln, mx, lane))
