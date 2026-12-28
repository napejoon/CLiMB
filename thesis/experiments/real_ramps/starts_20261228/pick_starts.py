"""Twenty starts for plans on the robot (PROTOCOL_TH.md 8.6), drawn at random before any of them is planned
there, with the ramp the port of NavFn predicts.   python pick_starts.py P1_SURVEY.npz

Drawn from the 2,080 starts of review_20261225/starts_G.csv with a fixed seed; no draw was thrown away.
Each is moved to the corner of its cell: Nav2 rounds a position to a cell, and a cell's middle lies on the edge
between two. near = the nine cells around the start do not all give the same ramp."""
import csv, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "..", "..", "..", "sim", "tools"))
import compare_costs as cc, navfn_exact as nx

if __name__ == "__main__":
    nx.setup(sys.argv[1], ROOT)
    with open(os.path.join(ROOT, "review_20261225", "starts_G.csv")) as f:
        pts = [(float(r["x"]), float(r["y"])) for r in csv.DictReader(f)]
    pick = sorted(random.Random(20261228).sample(pts, 20))
    _, o = nx.grid("G as driven")
    rows, hit = [], [0, 0]
    for k, p in enumerate(pick, 1):
        x, y = (o[i] + cc.RES * int((p[i] - o[i]) / cc.RES) for i in (0, 1))
        row = ["%02d" % k, "%.3f" % x, "%.3f" % y]
        for c in ("G as driven", "B50 as driven"):
            at = [nx.solve((c, (x + i * cc.RES, y + j * cc.RES), cc.GOAL, True, nx.KEEP, None))[1][0] for i in (0, -1, 1) for j in (0, -1, 1)]
            row += [at[0], "near" if len(set(at)) > 1 else ""]
        rows.append(row)
    with open(os.path.join(HERE, "plan_starts.csv"), "w", newline="\n", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(("id", "x", "y", "G", "G_near", "B50", "B50_near")); w.writerows(rows)
    print(open(os.path.join(HERE, "plan_starts.csv")).read())