"""Perfect-fit gates (11 Nov 2026): what the poke gates can't see.

F1 humps       local bumps the fit added (collision pushes): the fit's displacement minus its own smooth version, along the normal
F2 oversize    cloth-to-skin gap per body region (chest, waist, hips, upper arm, thigh), judged against the garment type's ease
F3 inflation   width of the fitted garment at each height against the source design scaled to the body
D1 arm drag    cloth below the waist that moves when only the arms move (skirts / hems weighted to the hands)
P6 idle pose   body through the cloth with the arms hanging (the standing idle)
"""
from __future__ import annotations

import numpy as np

# median / 90th-percentile gap limits in cm per region. None = the design decides (skirts, wide trousers, capes): info only.
EASE = {
    "suit":  dict(chest=(3.0, 5.0), waist=(4.0, 6.5), hips=(4.0, 6.5), upperarm=(3.0, 5.0), thigh=(4.0, 6.5)),
    "coat":  dict(chest=(4.0, 6.5), waist=(5.0, 8.0), hips=None, upperarm=(3.5, 6.0), thigh=None),
    "top":   dict(chest=(3.0, 5.0), waist=(4.5, 7.0), hips=None, upperarm=(3.5, 6.0), thigh=None),
    "dress": dict(chest=(2.5, 4.5), waist=(3.5, 6.0), hips=None, upperarm=(4.0, 7.0), thigh=None),
    "folk":  dict(chest=(4.0, 7.0), waist=(5.0, 8.0), hips=None, upperarm=None, thigh=None),
    "trousers": dict(chest=None, waist=(3.5, 6.0), hips=(4.0, 7.0), upperarm=None, thigh=(4.5, 8.0)),
    "full_character": dict(chest=(3.5, 6.0), waist=(4.5, 7.0), hips=None, upperarm=(3.5, 6.0), thigh=None),
}


def _adj(n, F):
    import scipy.sparse as sp
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    return A, np.asarray(A.sum(1)).ravel() + 1e-9


def normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def spatial_smooth(P, X, radius=0.05, sample=None):
    """average of X over all points within `radius` of each point (same spot = same value; works across layers and seams)"""
    from scipy.spatial import cKDTree
    t = cKDTree(P); out = np.zeros_like(X)
    idx = np.arange(len(P)) if sample is None else sample
    for i0 in range(0, len(idx), 20000):
        ii = idx[i0:i0 + 20000]
        nb = t.query_ball_point(P[ii], radius)
        out[ii] = np.array([X[n].mean(0) for n in nb])
    return out


def humps(G, G_shape, F, used=None, radius=0.05):
    """Per vertex: height (m) of the bump the fit added, along the normal: the fit's displacement minus its average over 5 cm
    around the point. The design's own folds are in G_shape, so they cancel; sleeve turns and slimming are smooth over 5 cm, so
    they cancel too; what is left is local pushes and pulls."""
    D = G - G_shape
    S = spatial_smooth(G_shape, D, radius)
    N = normals(G, F)
    h = np.abs(np.einsum("ij,ij->i", D - S, N))
    if used is not None:
        h = np.where(used, h, 0)
    return h


def region_gaps(body, G, F):
    """{region: gaps (cm)} from body skin points along their outward normal to the first cloth hit (outermost cloth not
    needed: the first hit is the cloth the skin sees)."""
    import trimesh
    from garmentfit.core import qa
    from garmentfit.core.weightrules import dominant
    bn = np.array(body.bones)[dominant(body)]
    bix = {n: i for i, n in enumerate(body.bones)}
    z = lambda b: body.rest[bix[b]][2, 3] if b in bix else None
    BN = qa.mesh_normals(body.verts, body.faces); BV = body.verts
    reg = {
        "chest": np.char.startswith(bn.astype(str), "spine_05") | np.char.startswith(bn.astype(str), "spine_04"),
        "waist": np.char.startswith(bn.astype(str), "spine_02") | np.char.startswith(bn.astype(str), "spine_01"),
        "hips": (bn == "pelvis") & (BV[:, 2] > (z("thigh_l") or 0) - 0.05),
        "upperarm": np.char.startswith(bn.astype(str), "upperarm"),
        "thigh": np.char.startswith(bn.astype(str), "thigh"),
    }
    tm = trimesh.Trimesh(G, F, process=False)
    out = {}
    for k, m in reg.items():
        idx = np.where(m)[0]
        if len(idx) < 20:
            continue
        idx = idx[:: max(1, len(idx) // 1500)]
        loc, ri, _ = tm.ray.intersects_location(BV[idx] + BN[idx] * 0.001, BN[idx], multiple_hits=False)
        if len(ri) < 0.5 * len(idx):           # region mostly not covered by this garment
            continue
        d = np.linalg.norm(loc - BV[idx][ri], axis=1)
        out[k] = 100.0 * d[d < 0.30]
    return out


def width_ratio(body, G, G_shape, WI, WV, used, step=0.02):
    """max over heights of (fitted radius / source radius) on torso cloth only (dominant bone spine / pelvis), so sleeves turned
    by the fit never count."""
    bn = np.array(body.bones)
    k = np.argmax(np.where(WI >= 0, WV, -1), axis=1); dom = bn[np.maximum(WI[np.arange(len(k)), k], 0)].astype(str)
    torso = used & (np.char.startswith(dom, "spine") | (dom == "pelvis"))
    if torso.sum() < 200:
        return 1.0, None
    lo, hi = G[torso, 2].min(), G[torso, 2].max(); worst = 1.0; at = None
    for z in np.arange(lo + 0.04, hi - 0.04, step):
        m = torso & (np.abs(G_shape[:, 2] - z) < step / 2)
        if m.sum() < 40:
            continue
        ra = np.median(np.linalg.norm(G[m, :2] - G[m, :2].mean(0), axis=1))
        rb = np.median(np.linalg.norm(G_shape[m, :2] - G_shape[m, :2].mean(0), axis=1))
        r = ra / max(rb, 1e-6)
        if r > worst:
            worst, at = r, z
    return worst, at


def perfect_gates(body, G, F, WI, WV, G_shape=None, gtype="suit", used=None, visible=None, log=None):
    """The F/D/P6 gate rows (same dict format as qa.run_gates)."""
    from garmentfit.core import qa, weightrules as wr
    rows = []

    def gate(gid, name, value, limit, unit, ok):
        rows.append(dict(id=gid, name=name, value=float(value), limit=limit, unit=unit, ok=bool(ok)))
        if log:
            log("%s %-44s %8.3f %s  (%s) %s" % (gid, name, value, unit, limit, "ok" if ok else "FAIL"))
    if used is None:
        used = np.zeros(len(G), bool); used[np.unique(F)] = True
    if G_shape is not None:
        h = humps(G, G_shape, F, used)
        n4 = int((h > 0.004).sum()); p = 1000 * float(np.percentile(h[used], 99.9))
        gate("F1", "Humps the fit added (points over 4 mm)", n4, "<= 20", "points", n4 <= 20)
        gate("F1", "Hump height, 99.9th percentile", p, "< 3", "mm", p < 3.0)
        r, at = width_ratio(body, G, G_shape, np.asarray(WI), np.asarray(WV), used)
        gate("F3", "Wider than the design (worst height)", 100 * (r - 1), "< 6", "%", r < 1.06)
    lim = EASE.get(gtype, EASE["suit"])
    gaps = region_gaps(body, G, F)
    for k, g in gaps.items():
        med, p90 = float(np.median(g)), float(np.percentile(g, 90))
        L = lim.get(k)
        if L is None:
            gate("F2", "Gap to the skin, %s (median, design)" % k, med, "info", "cm", True)
        else:
            gate("F2", "Gap to the skin, %s (median / p90 %.1f)" % (k, p90), med, "<= %.1f, p90 <= %.1f" % L, "cm", med <= L[0] and p90 <= L[1])
    ok_arm = wr.arm_mask(body, G, F)
    n, pct = wr.drag(body, G, WI, WV, ok_arm)
    gate("D1", "Cloth below the waist pulled by the arms", n, "0", "points", n == 0)
    bad = qa.poke(body, G, WI, WV, qa.POSES["arms_down"], visible=visible); pc = 100.0 * bad / max(1, used.sum())
    gate("P6", "Body through the cloth, standing idle (arms down)", pc, "< 0.5", "% of vertices", pc < 0.5)
    return rows


def neck_outside_collar(body, G, F, TI, TW, face_V, face_WI, face_WV, poses, band_cm=1.0):
    """Neck skin that ends up outside EVERY cloth layer below the collar's top edge (what the eye sees as 'the neck in front of
    the collar'), per pose. poses: {name: Dm}. Returns {name: (points outside, points checked)}."""
    import trimesh
    from garmentfit.core import qa
    bix = {n: i for i, n in enumerate(body.bones)}
    out = {}
    for name, D in poses.items():
        G2 = qa.skin(D, G, TI, TW); S2 = qa.skin(D, face_V, face_WI, face_WV)
        n1 = (D[bix["neck_01"]] @ np.r_[body.rest[bix["neck_01"]][:3, 3], 1])[:3]
        rc = np.linalg.norm(G2[:, :2] - n1[:2], axis=1); ac = np.degrees(np.arctan2(G2[:, 0] - n1[0], -(G2[:, 1] - n1[1])))
        near = (rc < 0.10) & (G2[:, 2] > n1[2] - 0.04) & (G2[:, 2] < n1[2] + 0.15)
        rs = np.linalg.norm(S2[:, :2] - n1[:2], axis=1); as_ = np.degrees(np.arctan2(S2[:, 0] - n1[0], -(S2[:, 1] - n1[1])))
        sel = (rs < 0.10) & (S2[:, 2] > n1[2] - 0.02)
        top = np.full(len(S2), -np.inf)
        for lo in range(-180, 180, 15):
            mc = near & (ac >= lo) & (ac < lo + 15); ms = sel & (as_ >= lo) & (as_ < lo + 15)
            if mc.sum() > 3:
                top[ms] = np.percentile(G2[mc, 2], 98)
        sel &= S2[:, 2] < top - band_cm / 100
        P = S2[sel]
        if len(P) == 0:
            out[name] = (0, 0); continue
        org = np.c_[np.full(len(P), n1[0]), np.full(len(P), n1[1]), P[:, 2]]
        dr = P - org; dr[:, 2] = 0; dist = np.linalg.norm(dr, axis=1); dr /= dist[:, None] + 1e-9
        locs, ri, _ = trimesh.Trimesh(G2, F, process=False).ray.intersects_location(org, dr, multiple_hits=True)
        beyond = np.zeros(len(P), int)
        if len(ri):
            dh = np.linalg.norm(locs - org[ri], axis=1); np.add.at(beyond, ri, (dh > dist[ri] + 0.001).astype(int))
        out[name] = (int((beyond == 0).sum()), int(len(P)))
    return out
