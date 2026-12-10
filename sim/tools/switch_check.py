"""Review item 7 (10 Dec 2026): why the rehearsal plans under G switched ramps.
Per /plan: the ramp it crosses, and NavFn's margin from the plan's start to its goal (cost over the
12 deg ramp minus over the 1:12 ramp, m of free floor; + = 1:12 cheaper) on (a) the global costmap
the robot had at that moment (from the bag) and (b) the static G grid with the robot's inflation.
Then: cells at 253..254 in the recorded costmap that the static one does not have, near each ramp.

  python3 switch_check.py TOOLS_DIR BAG RAMPS_JSON SURVEY_DIR   (SURVEY_DIR holds cost_G.yaml)"""
import json, os, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import compare_costs as cc
rc, fig = cc.rc, cc.fig
bag, ramps_json, survey_dir = sys.argv[2:5]
ramps = {r["name"]: r for r in json.load(open(ramps_json, encoding="utf-8"))["ramps"]}
grids, plans = [], []
for topic, _, m, t in rc.bag_messages(bag, ["/global_costmap/costmap", "/plan"]):
    if topic == "/plan":
        plans.append((t, np.array([(q.pose.position.x, q.pose.position.y) for q in m.poses])))
    else:
        i = m.info
        grids.append((t, np.array(m.data, dtype=np.int16).reshape(i.height, i.width), (i.origin.position.x, i.origin.position.y), i.resolution))
grids.sort(key=lambda g: g[0]); plans.sort(key=lambda p: p[0])
assert all(abs(g[3] - cc.RES) < 1e-6 for g in grids)

def internal(o):   # costmap_2d's published 0..100 back to 0..255 (inverse of its translation table)
    out = np.where(o < 0, 255, np.where(o >= 100, 254, np.where(o == 99, 253, 1 + np.round((o - 1) * 251 / 97.0))))
    return np.where(o == 0, 0, out).astype(np.int64)

occ, sorigin = rc.read_base(os.path.join(survey_dir, "cost_G.yaml"))
static_full = cc.costmap(occ)
CROP = (-8.0, 13.0, -5.0, 5.0)
def crop(cm, origin):
    r0, c0 = cc.to_rc(CROP[0], CROP[2], origin); r1, c1 = cc.to_rc(CROP[1], CROP[3], origin)
    box = (slice(max(r0, 0), r1), slice(max(c0, 0), c1))
    return cm[box], (origin[0] + box[1].start * cc.RES, origin[1] + box[0].start * cc.RES)

def margin(cm, origin, start, goal):
    nav = cc.navfn_step(cm)
    X, Y = cc.cell_xy(nav.shape, origin)
    block = {k: cc.ramp_mask(r, X, Y) for k, r in ramps.items()}
    grc = cc.to_rc(*goal, origin); src = cc.to_rc(*start, origin)
    J = {}
    for k, other in ((cc.GENTLE, cc.STEEP), (cc.STEEP, cc.GENTLE)):
        J[k] = cc.navfn_potential(np.where(block[other], np.nan, nav), grc)[src]
    return (J[cc.STEEP] - J[cc.GENTLE]) / cc.FREE_M

st_cm, st_o = crop(static_full, sorigin)
t0 = plans[0][0]
prev, switches = None, 0
print(" t(s)   start x  start y   ramp        margin recorded  margin static  extra lethal cells (1:12 side / 12 deg side)")
for tp, path in plans:
    over = fig.crossed(path, list(ramps.values()))
    name = " and ".join(over) or "none"
    if prev is not None and name != prev:
        switches += 1
    prev = name
    before = [g for g in grids if g[0] <= tp] or grids[:1]
    _, o, gorigin, _ = before[-1]
    rec = internal(o)
    # put the recorded grid on the static grid's cells (same 0.1 m lattice)
    dc, dr = int(round((gorigin[0] - sorigin[0]) / cc.RES)), int(round((gorigin[1] - sorigin[1]) / cc.RES))
    full = np.full(static_full.shape, 255, np.int64)
    h, w = rec.shape
    full[dr:dr + h, dc:dc + w] = rec[:static_full.shape[0] - dr, :static_full.shape[1] - dc]
    rc_cm, rc_o = crop(full, sorigin)
    mr = margin(rc_cm, rc_o, path[0], path[-1]); ms = margin(st_cm, st_o, path[0], path[-1])
    X, Y = cc.cell_xy(full.shape, sorigin)
    new = (full >= 253) & (full != 255) & (static_full < 253) & (X > 3.0) & (X < 6.0)
    side_g = int((new & (Y < 0.09) & (Y > -1.3)).sum()); side_s = int((new & (Y >= 0.09) & (Y < 1.4)).sum())
    print("%5.1f   %6.2f  %6.2f   %-10s  %+8.2f        %+8.2f       %4d / %4d" % ((tp - t0) * 1e-9, path[0, 0], path[0, 1], name, mr, ms, side_g, side_s))
print("plans %d, ramp changes %d, costmaps %d" % (len(plans), switches, len(grids)))