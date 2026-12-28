"""How much cheaper the 1:12 route is than the 12 deg route in NavFn's own costs, at the starts of the real drives.
python margins.py P1_SURVEY.npz   (28 Dec 2026; offline, no drive)"""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "..", "..", "..", "sim", "tools"))
import compare_costs as cc, navfn_exact as nx
P = {"start 1 (9 Dec)": cc.TAPE, "start 2 = P1": (-1.40, .30), "start 3 = P2": (1.40, -.70), "start 4 = P3b": (3.00, .90),
     "P3, given up": (3.00, 1.20), "plan 03, the miss": (-2.532, .763)}
if __name__ == "__main__":
    nx.setup(sys.argv[1], ROOT)
    print("start 1 is", cc.TAPE, "; the miss lies %.2f m from it" % math.dist(cc.TAPE, P["plan 03, the miss"]))
    for name, p in P.items():
        for c in ("G as driven", "B50 as driven"):
            v = {k: nx.solve((c, p, cc.GOAL, True, nx.KEEP, k))[1] for k in (None, cc.GENTLE, cc.STEEP)}
            print("%-18s %-4s takes %-7s  1:12 route cheaper by %+.2f m" % (name, c.split()[0], v[None][0], v[cc.GENTLE][1] - v[cc.STEEP][1]))