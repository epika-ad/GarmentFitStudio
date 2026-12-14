import sys, json, numpy as np
WHO = sys.argv[1]; TARGET = float(sys.argv[2]); D = "C:/Users/user/Documents/CharacterFix/work/night/"
J = json.load(open(D + "chestdump18_%s.json" % WHO)); B = J["bones"]; CS = np.array(J["cs"]); LOC = np.array(J["loc"]); F0 = J["F0"]; N = len(CS)
def qm(a, b):
    x1, y1, z1, w1 = a; x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])
qc = lambda q: np.array([-q[0], -q[1], -q[2], q[3]])
def qrot(q, v): u = q[:3]; w = q[3]; return v + 2 * w * np.cross(u, v) + 2 * np.cross(u, np.cross(u, v))
def aa(ax, th): return np.r_[ax * np.sin(th / 2), np.cos(th / 2)]
iS, iE, iW = B.index("spine_05"), B.index("lowerarm_l"), B.index("hand_l"); PTS = [B.index(b) for b in B[3:]]
def metric(f, th):
    S = CS[f, iS]; E = CS[f, iE, :3]; W = CS[f, iW, :3]; fwd = qrot(S[3:], np.array([0, 1.0, 0]))
    ax = np.cross(W - E, fwd); ax /= np.linalg.norm(ax); R = aa(ax, th)
    ys = []
    for i in PTS:
        p = E + qrot(R, CS[f, i, :3] - E); v = qrot(qc(S[3:]), p - S[:3])
        if abs(v[2]) < 22 and abs(v[0]) < 30: ys.append(v[1])
    return (min(ys) if ys else 99.0), R, ax
need = np.zeros(N); before = np.zeros(N)
for f in range(N):
    m0 = metric(f, 0)[0]; before[f] = m0
    if m0 >= TARGET: continue
    lo, hi = 0.0, np.radians(45)
    for _ in range(25):
        mid = (lo + hi) / 2
        if metric(f, mid)[0] >= TARGET: hi = mid
        else: lo = mid
    need[f] = hi
mx = np.array([need[max(0, f - 8):f + 9].max() for f in range(N)])
th = np.array([mx[max(0, f - 6):f + 7].mean() for f in range(N)])
newloc = LOC.copy(); after = np.zeros(N)
for f in range(N):
    if th[f] < 1e-4: after[f] = before[f]; continue
    m, R, ax = metric(f, th[f]); after[f] = m
    Ql = CS[f, iE, 3:]; newloc[f] = qm(LOC[f], qm(qc(Ql), qm(R, Ql)))
for f in range(1, N):
    if newloc[f] @ newloc[f - 1] < 0: newloc[f] = -newloc[f]
act = np.where(th > 1e-4)[0]
print("%s: chest gesture frames needing help %s; forearm turn max %.1f deg; closest before %.1f cm (frame %d), after %.1f cm" % (WHO, (F0 + act[0], F0 + act[-1]) if len(act) else None, np.degrees(th.max()), before.min(), F0 + before.argmin(), after.min()))
for f in range(0, N, 30):
    if th[f] > 1e-4 or before[f] < 20: print("  frame %d: before %.1f after %.1f turn %.1f" % (F0 + f, before[f], after[f], np.degrees(th[f])))
json.dump({"F0": F0, "loc": newloc.tolist(), "changed": [int(F0 + f) for f in act]}, open(D + "chestfix18_%s.json" % WHO, "w"))
