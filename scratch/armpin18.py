"""armpin18.py WHO: hold each resting hand still on the table (2-bone arm IK, hand rotation held), fingers come along. Writes armpin18_<WHO>_out.json."""
import sys, json, numpy as np
WHO = sys.argv[1]; D = "C:/Users/user/Documents/CharacterFix/work/night/"
J = json.load(open(D + "armdump18_%s.json" % WHO)); SURF, N, B = J["SURF"], J["N"], J["bones"]
CS = np.array(J["cs"]); LOC = np.array(J["loc"])          # CS: N x nb x 7 (pos, quat xyzw); LOC: N x 6 x 4
bi = {b: i for i, b in enumerate(B)}
def qm(a, b):
    x1, y1, z1, w1 = a; x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])
qc = lambda q: np.array([-q[0], -q[1], -q[2], q[3]])
def qrot(q, v): u = q[:3]; w = q[3]; return v + 2 * w * np.cross(u, v) + 2 * np.cross(u, np.cross(u, v))
def between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); c = np.cross(a, b); s = np.linalg.norm(c); d = np.clip(a @ b, -1, 1)
    if s < 1e-9: return np.array([0, 0, 0, 1.0])
    th = np.arctan2(s, d); ax = c / s; return np.r_[ax * np.sin(th / 2), np.cos(th / 2)]
def slerp(a, b, t):
    if a @ b < 0: b = -b
    d = np.clip(a @ b, -1, 1)
    if d > 0.9995: r = a + (b - a) * t; return r / np.linalg.norm(r)
    th = np.arccos(d); return (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / np.sin(th)
ss = lambda t: t * t * (3 - 2 * t)
PEN = {"r": (2080, 2632), "l": (2632, N)}; PUSH = (2495, 2610)
FING = ("index", "middle", "ring", "pinky", "thumb")
out = {}; rep = []
for s in ("l", "r"):
    iu, il, ih = bi["upperarm_" + s], bi["lowerarm_" + s], bi["hand_" + s]
    tips = [bi["%s_03_%s" % (fn, s)] for fn in FING]
    P = CS[:, :, :3]; Q = CS[:, :, 3:]
    touch = (P[:, tips, 2] < SURF + 0.6).sum(1) >= 2
    low = P[:, ih, 2] < SURF + 6
    ok = touch & low
    for f in range(N):
        if PEN[s][0] <= f < PEN[s][1] or PUSH[0] <= f < PUSH[1]: ok[f] = False
    for f in range(1, N - 5):
        if not ok[f] and ok[f - 1] and ok[f + 1:f + 5].any() and not (PEN[s][0] <= f < PEN[s][1] or PUSH[0] <= f < PUSH[1]): ok[f] = True
    ivs = []; f = 0
    while f < N:
        if ok[f]:
            g = f
            while g + 1 < N and ok[g + 1]: g += 1
            if g - f + 1 >= 12: ivs.append((f, g))
            f = g + 1
        else: f += 1
    newloc = LOC[:, [0, 1, 2] if s == "l" else [3, 4, 5]].copy()
    slide_b, slide_a, reach_miss = [], [], 0
    newtips = P[:, tips].copy()
    for f0, f1 in ivs:
        pins = [(f0, P[f0, ih].copy(), Q[f0, ih].copy())]
        for f in range(f0, f1 + 1):
            if np.linalg.norm(P[f, ih] - pins[-1][1]) > 6.0 and f - pins[-1][0] > 10: pins.append((f, P[f, ih].copy(), Q[f, ih].copy()))
        for f in range(f0, f1 + 1):
            k = max(i for i, pp in enumerate(pins) if pp[0] <= f)
            Wt, Qt = pins[k][1], pins[k][2]
            if k > 0 and f < pins[k][0] + 8:
                t = ss((f - pins[k][0]) / 8.0); Wt = pins[k - 1][1] * (1 - t) + Wt * t; Qt = slerp(pins[k - 1][2], Qt, t)
            ramp = 8
            if f > f1 - ramp:
                t = ss((f1 - f) / float(ramp)); Wt = P[f, ih] * (1 - t) + Wt * t; Qt = slerp(Q[f, ih], Qt, t)
            S, E, W = P[f, iu], P[f, il], P[f, ih]; Qu, Ql, Qh = Q[f, iu], Q[f, il], Q[f, ih]
            a, b = np.linalg.norm(E - S), np.linalg.norm(W - E); d = np.linalg.norm(Wt - S); u = (Wt - S) / d
            if d > a + b - 0.05 or d < abs(a - b) + 0.05: reach_miss += 1
            d = np.clip(d, abs(a - b) + 0.05, a + b - 0.05)
            pv = (E - S) - ((E - S) @ u) * u; pv /= np.linalg.norm(pv)
            x = (a * a - b * b + d * d) / (2 * d); h = np.sqrt(max(a * a - x * x, 0)); E2 = S + u * x + pv * h; W2 = S + u * d
            Ru = between(E - S, E2 - S); Rl = between(qrot(Ru, W - E), W2 - E2)
            iL = 0
            newloc[f, 0] = qm(newloc[f, 0], qm(qc(Qu), qm(Ru, Qu)))
            newloc[f, 1] = qm(LOC[f, 1 if s == "l" else 4], qm(qc(Ql), qm(qm(qc(Ru), qm(Rl, Ru)), Ql)))
            Ql2 = qm(Rl, qm(Ru, Ql)); newloc[f, 2] = qm(qc(Ql2), Qt)
            Rh = qm(Qt, qc(Qh))
            for j, ti in enumerate(tips): newtips[f, j] = W2 + qrot(Rh, P[f, ti] - W)
        for f in range(f0 + 1, f1 + 1):
            for j, ti in enumerate(tips):
                if P[f, ti, 2] < SURF + 0.6:
                    slide_b.append(np.linalg.norm(P[f, ti, :2] - P[f - 1, ti, :2])); slide_a.append(np.linalg.norm(newtips[f, j, :2] - newtips[f - 1, j, :2]))
    for f in range(1, N):
        for k in range(3):
            if newloc[f, k] @ newloc[f - 1, k] < 0: newloc[f, k] = -newloc[f, k]
    under = (newtips[:, :, 2] < SURF - 0.7).sum()
    out[s] = newloc.tolist()
    rep.append("hand %s: %d resting spans (%d frames), fingertip slide per frame before %.3f cm (total %.0f cm) after %.3f cm (total %.0f cm); out of reach %d frames; tips below wood after %d" % (
        s, len(ivs), sum(g - f + 1 for f, g in ivs), np.mean(slide_b) if slide_b else 0, np.sum(slide_b), np.mean(slide_a) if slide_a else 0, np.sum(slide_a), reach_miss, under))
    rep.append("   spans: %s" % ivs)
json.dump(out, open(D + "armpin18_%s_out.json" % WHO, "w")); print("\n".join(rep))
