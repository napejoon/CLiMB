"""If the ramps and panels are put back d metres to the right (seen from below) along the step, does the
planner on a grid made for that new place still take the predicted ramp at P1..P3? And with the OLD grid
the plan cannot change at all; only the wheels' place on the board does."""
import copy, json, os, shutil, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "..", "..", "..", "sim", "tools"))
import numpy as np
import navfn_exact as nx, compare_costs as cc, real_costmap as rc
import types, contextlib, io
P = {"P1": (-1.40, .30), "P2": (1.40, -.70), "P3": (3.00, 1.20), "taped": cc.TAPE}
def main(d):
    s = json.load(open(ROOT + "/ramps_20261207.json", encoding="utf-8"))
    a, b = np.array(s["step"]["line"]); u = (b - a)/np.linalg.norm(b - a)
    for r in s["ramps"]: r["foot"] = (np.array(r["foot"]) + d*u).tolist()
    t = tempfile.mkdtemp(); json.dump(s, open(t + "/ramps_20261207.json", "w"))
    for q in ("limit.json",): shutil.copy(ROOT + "/" + q, t)
    shutil.copytree(ROOT + "/survey_20261207", t + "/survey_20261207")
    # panels: the obstacle cells just above the step, between the walls, go with the ramps
    with np.load(ROOT + "/survey_20261207/p1.npz") as z: k = {n: z[n] for n in z.files}
    ox, oy = k["origin"]; T = k["tall"].copy()
    J, I = np.indices(T.shape); X = ox + (k["i0"]+I+.5)*.05; Y = oy + (k["j0"]+J+.5)*.05
    n = np.array([-u[1], u[0]]); al = (X-a[0])*u[0]+(Y-a[1])*u[1]; up = (X-a[0])*n[0]+(Y-a[1])*n[1]
    seam = 1.787
    left, right = (up >= -.05)&(up < .3)&(al > .07)&(al < seam), (up >= -.05)&(up < .3)&(al >= seam)&(al < 3.55)
    row = T.max(); T[left | right] = 0
    T[(up >= 0)&(up < .1)&(al > 0)&(al < .85 + d)] = row; T[(up >= 0)&(up < .1)&(al > 2.80 + d)&(al < 3.65)] = row
    k["tall"] = T; np.savez(t + "/p.npz", **k)
    with contextlib.redirect_stdout(io.StringIO()):
        rc.cmd_survey(types.SimpleNamespace(scan=t + "/p.npz", ramps=t + "/ramps_20261207.json", out=t + "/s.npz"))
    nx.setup(t + "/s.npz", t); out = []
    for name, p in P.items():
        for c in ("G as driven", "B50 as driven"):
            w = {nx.solve((c, (p[0]+i, p[1]+j), cc.GOAL, True, nx.KEEP, None))[1][0] for i in (-.1, 0, .1) for j in (-.1, 0, .1)}
            out.append("%s %s: %s" % (name, c.split()[0], "/".join(sorted(w))))
    shutil.rmtree(t); return "shift %+.2f m | " % d + " | ".join(out)
if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(6) as pool:
        for l in pool.imap(main, [-.3, -.2, -.1, -.05, 0, .05, .1, .2, .3]): print(l, flush=True)