"""Sleeves onto the arms without reshaping them (12 Nov 2026, keep-shape fits).

The garment body stays exactly as modelled (no pose fit of the spine or collarbones: that bent Tripo suits like scoliosis). Each
sleeve is found as a tube around its own axis, then turned as two rigid pieces about the garment's shoulder point and elbow point
so it lies along the character's upper arm and forearm; a short blend at the shoulder keeps it joined to the jacket and a short
blend at the elbow keeps the bend smooth. Sleeve points then follow upperarm / lowerarm by their place along the sleeve.
"""
from __future__ import annotations

import numpy as np


def _rot(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _smooth(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def rig_sleeves(G, F, WI, WV, body, log=print):
    """Returns G, WI, WV, info."""
    G = G.copy(); WI = np.asarray(WI).copy(); WV = np.asarray(WV, np.float32).copy(); K = WI.shape[1]
    bix = {n: i for i, n in enumerate(body.bones)}; P = lambda n: body.rest[bix[n]][:3, 3]
    info = {}
    from scipy.spatial import cKDTree
    from garmentfit.core.weightrules import dominant
    bn = np.array(body.bones)[dominant(body)].astype(str)
    legskin = np.array([b.startswith(("thigh", "calf", "pelvis", "foot", "ball")) for b in bn])
    dd_, jj_ = cKDTree(body.verts).query(G)
    legcloth = legskin[jj_] & (dd_ < 0.08)
    for s in "lr":
        if not all(n + s in bix for n in ("upperarm_", "lowerarm_", "hand_")):
            continue
        J, E, Wr = P("upperarm_" + s), P("lowerarm_" + s), P("hand_" + s)
        sx = np.sign(J[0]) or (1.0 if s == "l" else -1.0)
        # start from the character's own arm line (a cape or a jacket slung over one shoulder hangs beside the arm, not around it),
        # then refine the sleeve axis twice on the points that form a tube around it
        def seg_dist(X, a, b):
            ab = b - a; t_ = np.clip((X - a) @ ab / (ab @ ab), 0, 1); return np.linalg.norm(X - (a + np.outer(t_, ab)), axis=1)
        Wx = Wr + (Wr - E) * 0.10
        dline = np.minimum(seg_dist(G, J, E), seg_dist(G, E, Wx))
        dline[legcloth] = 9.0                                 # trousers next to the hand are never sleeve
        cand = (dline < 0.15) & (sx * G[:, 0] > sx * J[0] + 0.08)
        if cand.sum() < 100:
            continue
        for it_ in range(4):
            c = G[cand].mean(0); _, _, Vt = np.linalg.svd(G[cand] - c, full_matrices=False); d = Vt[0]
            if sx * d[0] < 0:
                d = -d                                        # pointing outward, toward the cuff
            u_ = (G - c) @ d; rad_ = np.linalg.norm((G - c) - np.outer(u_, d), axis=1)
            rlim = np.percentile(rad_[cand], 80) * 1.4 + 0.01
            # 12 Nov: after the first pass the tube itself is followed (not only points near the character's arm line), so a sleeve
            # that hangs further out than the arm (long coat 575bbfcb) is found whole; leg cloth and the body side stay excluded
            near = (dline < 0.15) if it_ == 0 else (~legcloth)
            cand = cand & (rad_ < rlim) | (near & (rad_ < rlim) & (sx * G[:, 0] > sx * J[0] + 0.08) & (u_ > u_[cand].min() - 0.02))
        u = (G - c) @ d
        u_cuff = np.percentile(u[cand], 99.5)
        u_sh = (J[0] - c[0]) / d[0] if abs(d[0]) > 1e-3 else u[cand].min()
        S0 = c + d * u_sh
        rad = np.linalg.norm((G - c) - np.outer(u, d), axis=1)
        r_max = np.percentile(rad[cand], 95) + 0.03
        # soft membership (no hard edge at the armpit: a hard edge tore the triangles joining sleeve and jacket side)
        memb = _smooth((r_max + 0.03 - rad) / 0.08) * _smooth((sx * G[:, 0] - (sx * J[0] - 0.08)) / 0.08) * _smooth((u - (u_sh - 0.06)) / 0.06)
        memb *= (u < u_cuff + 0.05)
        sl = memb > 1e-3
        Lg = max(u_cuff - u_sh, 0.1); t = (u - u_sh) / Lg
        # 12 Nov: aim the sleeve from its own shoulder point S0 at the ELBOW JOINT (not parallel to the bone: S0 sits ~5 cm off the
        # joint line, which left the whole sleeve 4-5 cm off the forearm and the arm poking out of its back in the idle), then from
        # the elbow at the wrist. The arm then runs down the middle of the sleeve.
        a = np.linalg.norm(E - S0); te = float(np.clip(a / Lg, 0.3, 0.85))
        R1 = _rot(d, E - S0)
        Pe = S0 + d * te * Lg; Pe1 = S0 + R1 @ (Pe - S0)
        R2 = _rot(R1 @ d, Wr - Pe1)
        X = G[sl] - S0
        up = S0 + X @ R1.T
        lo = Pe1 + (up - Pe1) @ R2.T
        we = _smooth((t[sl] - te + 0.06) / 0.12)                  # elbow blend
        Pn = up * (1 - we[:, None]) + lo * we[:, None]
        ws = _smooth(t[sl] / 0.25) * memb[sl]                    # shoulder blend + soft edge: joined to the jacket
        G[sl] = G[sl] * (1 - ws[:, None]) + Pn * ws[:, None]
        # weights: shoulder part keeps its own (collarbone / chest), then upper arm, then forearm, past the wrist the hand
        idx = np.where(sl)[0]
        for k, v in enumerate(idx):
            acc = {}
            for q in range(K):
                if WI[v, q] >= 0 and WV[v, q] > 0:
                    acc[int(WI[v, q])] = acc.get(int(WI[v, q]), 0) + float(WV[v, q]) * (1 - ws[k])
            tw = t[v]; e = we[k]
            hand = float(_smooth((tw - 1.0) / 0.05))
            acc[bix["upperarm_" + s]] = acc.get(bix["upperarm_" + s], 0) + ws[k] * (1 - e)
            acc[bix["lowerarm_" + s]] = acc.get(bix["lowerarm_" + s], 0) + ws[k] * e * (1 - hand)
            acc[bix["hand_" + s]] = acc.get(bix["hand_" + s], 0) + ws[k] * e * hand
            top = sorted(acc.items(), key=lambda x: -x[1])[:K]; tot = sum(w for _, w in top) or 1
            WI[v] = -1; WV[v] = 0
            for q, (b, w) in enumerate(top):
                WI[v, q] = b; WV[v, q] = w / tot
        # 12 Nov (stage check, O10 from behind): the forearm skin also follows the lowerarm TWIST bones (the hand turns inward in
        # the idle), a sleeve on lowerarm alone let the skin rotate out through the back of the sleeve. The forearm part of the sleeve
        # now copies the weights of the arm skin under it (all arm bones incl. twists), blended in from the elbow.
        from garmentfit.core.weightrules import _dense, _sparse
        nb = len(body.bones)
        armskin = np.array([b.startswith(("lowerarm", "upperarm", "hand")) and b.endswith("_" + s) for b in bn])
        if armskin.any():
            ai = np.where(armskin)[0]; tree = cKDTree(body.verts[ai])
            fi = idx[we > 0.02]
            if len(fi):
                k = 6; dd, jj = tree.query(G[fi], k=k); wgt = 1.0 / (dd + 0.005); wgt /= wgt.sum(1, keepdims=True)
                Bd = np.zeros((len(fi), nb), np.float32)
                bd_all = _dense(body.w_idx[ai], body.w_val[ai], nb)
                for q in range(k):
                    Bd += bd_all[jj[:, q]] * wgt[:, q:q + 1]
                Cd = _dense(WI[fi], WV[fi], nb); e_ = (we[np.searchsorted(idx, fi)] * ws[np.searchsorted(idx, fi)])[:, None]
                Dm = Cd * (1 - e_) + Bd * e_; wi_, wv_ = _sparse(Dm, K); WI[fi] = wi_; WV[fi] = wv_
        info[s] = dict(points=int(sl.sum()), sleeve_len_cm=round(100 * Lg, 1), arm_len_cm=round(100 * (a + np.linalg.norm(Wr - E)), 1),
                       turn_deg=round(float(np.degrees(np.arccos(np.clip(d @ (E - J) / np.linalg.norm(E - J), -1, 1)))), 1))
    if log:
        log("sleeves turned onto the arms (shape kept): %s" % info)
    return G, WI, WV, info


def rig_legs(G, F, WI, WV, body, log=print):
    """Trouser legs turned as two rigid pieces (hip->knee, knee->ankle incl. the shoe) onto the character's legs; skirts and
    wide hems are not tubes around the leg, so they stay. Leg points then take the body's own leg-skin weights."""
    from scipy.spatial import cKDTree
    from garmentfit.core.weightrules import dominant, _dense, _sparse
    G = G.copy(); WI = np.asarray(WI).copy(); WV = np.asarray(WV, np.float32).copy(); K = WI.shape[1]
    bix = {n: i for i, n in enumerate(body.bones)}; P = lambda n: body.rest[bix[n]][:3, 3]
    bn = np.array(body.bones)[dominant(body)].astype(str); nb = len(body.bones)
    info = {}
    for s in "lr":
        if not all(n + s in bix for n in ("thigh_", "calf_", "foot_")):
            continue
        J, Kn, A = P("thigh_" + s), P("calf_" + s), P("foot_" + s)
        sx = np.sign(J[0]) or (1.0 if s == "l" else -1.0)
        side = sx * (G[:, 0] - (P("pelvis")[0] if "pelvis" in bix else 0)) > 0.005
        def seg_dist(X, a, b):
            ab = b - a; t_ = np.clip((X - a) @ ab / (ab @ ab), 0, 1); return np.linalg.norm(X - (a + np.outer(t_, ab)), axis=1)
        dline = np.minimum(seg_dist(G, J, Kn), seg_dist(G, Kn, A))
        cand = side & (dline < 0.16) & (G[:, 2] < J[2] - 0.12) & (G[:, 2] > A[2] + 0.05)
        if cand.sum() < 150:
            continue
        # garment leg axis: centres of horizontal slices of the candidate points (a tube; a skirt slice is far wider)
        zs = np.linspace(A[2] + 0.08, J[2] - 0.15, 10); cs = []
        for z in zs:
            m = cand & (np.abs(G[:, 2] - z) < 0.02)
            if m.sum() > 15:
                c = G[m, :2].mean(0); r = np.percentile(np.linalg.norm(G[m, :2] - c, axis=1), 90)
                if r < 0.13:
                    cs.append(np.r_[c, z])
        if len(cs) < 5:
            continue
        cs = np.array(cs); ck = np.polyfit(cs[:, 2], cs[:, :2], 1)            # x(z), y(z) of the garment leg axis
        at = lambda z: np.r_[np.polyval(ck[:, 0], z), np.polyval(ck[:, 1], z), z]
        gH, gK, gA = at(J[2]), at(Kn[2]), at(A[2])
        R1 = _rot(gK - gH, Kn - J); R2 = _rot(R1 @ (gA - gK), A - Kn)
        X = G - gH; up = gH + X @ R1.T; gK1 = gH + R1 @ (gK - gH); lo = gK1 + (up - gK1) @ R2.T
        z = G[:, 2]; wk = _smooth((Kn[2] + 0.06 - z) / 0.12)
        Pn = up * (1 - wk[:, None]) + lo * wk[:, None]
        # tube membership: near the garment axis at that height, below the crotch blend
        cz = np.stack([np.polyval(ck[:, 0], z), np.polyval(ck[:, 1], z)], 1); rr = np.linalg.norm(G[:, :2] - cz, axis=1)
        memb = side.astype(float) * _smooth((0.15 - rr) / 0.05) * _smooth((J[2] - 0.04 - z) / 0.14) * (z < J[2])
        G = G * (1 - memb[:, None]) + Pn * memb[:, None]
        info[s] = dict(points=int((memb > 0.5).sum()), turn_thigh_deg=round(float(np.degrees(np.arccos(np.clip((gK - gH) @ (Kn - J) / np.linalg.norm(gK - gH) / np.linalg.norm(Kn - J), -1, 1)))), 1))
        # weights: the body's own leg skin under the moved points
        legskin = np.array([b.startswith(("thigh", "calf", "foot", "ball", "pelvis")) and (b.endswith("_" + s) or b == "pelvis") for b in bn])
        idx = np.where(memb > 0.05)[0]
        if len(idx) and legskin.any():
            li = np.where(legskin)[0]; _, j = cKDTree(body.verts[li]).query(G[idx])
            Bd = _dense(body.w_idx[li[j]], body.w_val[li[j]], nb); Cd = _dense(WI[idx], WV[idx], nb)
            Dm = Cd * (1 - memb[idx, None]) + Bd * memb[idx, None]
            wi, wv = _sparse(Dm, K); WI[idx] = wi; WV[idx] = wv
    if log:
        log("trouser legs turned onto the legs (shape kept): %s" % info)
    return G, WI, WV, info
