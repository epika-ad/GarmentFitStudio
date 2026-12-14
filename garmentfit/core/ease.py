"""Take in oversized cloth (11 Nov 2026). AI garments (Tripo, Meshy) often have puffy upper sleeves and baggy torsos; slimming the
whole garment by a factor pulls the tight parts into the body. This moves each cloth point toward the skin only where its gap
is larger than the region's limit, with a soft knee (no flat-pressed look), and the move is averaged over the space around each
point ("same spot = same move"), so layers (shirt, waistcoat, jacket) and folds keep their order and shape.
"""
from __future__ import annotations

import numpy as np

# cm: gaps below `knee` are untouched; above it they are squeezed so that no gap ends above `cap`
LIMITS = {
    "suit": dict(chest=(2.0, 3.5), waist=(2.5, 4.5), hips=(2.5, 4.5), upperarm=(1.8, 3.2), lowerarm=(1.8, 3.5), thigh=(2.5, 4.5), calf=(2.5, 5.0)),
    "coat": dict(chest=(2.5, 4.5), waist=(3.0, 5.5), upperarm=(2.0, 3.8), lowerarm=(2.0, 4.0)),
    "top": dict(chest=(2.0, 3.8), waist=(2.5, 5.0), upperarm=(2.0, 3.8), lowerarm=(2.0, 4.0)),
    "dress": dict(chest=(1.6, 3.0), waist=(2.0, 3.8), upperarm=(2.2, 4.5)),
    "folk": dict(chest=(2.5, 4.5), waist=(3.0, 5.5)),
    "trousers": dict(waist=(2.0, 3.8), hips=(2.5, 4.5), thigh=(3.0, 5.5)),
}


def regions(body):
    """region name per body vertex (None = not limited)"""
    from garmentfit.core.weightrules import dominant
    bn = np.array(body.bones)[dominant(body)].astype(str)
    r = np.full(len(bn), None, object)
    for key, pre in (("chest", ("spine_04", "spine_05", "clavicle")), ("waist", ("spine_01", "spine_02", "spine_03")), ("hips", ("pelvis",)),
                     ("upperarm", ("upperarm",)), ("lowerarm", ("lowerarm",)), ("thigh", ("thigh",)), ("calf", ("calf",))):
        m = np.zeros(len(bn), bool)
        for p in pre:
            m |= np.char.startswith(bn, p)
        r[m] = key
    return r


def tighten(G, F, body, gtype="suit", used=None, radius=0.04, limits=None, log=print):
    """Returns the tightened G and stats. Cloth is only ever moved toward the skin, never past `knee`."""
    from scipy.spatial import cKDTree
    from garmentfit.core import qa
    from garmentfit.core.fitgates import spatial_smooth
    lim = limits or LIMITS.get(gtype, LIMITS["suit"])
    BV = body.verts; BN = qa.mesh_normals(BV, body.faces); reg = regions(body)
    d, j = cKDTree(BV).query(G)
    s = np.einsum("ij,ij->i", G - BV[j], BN[j])                       # signed gap along the skin normal
    knee = np.array([lim.get(r, (np.inf, np.inf))[0] if r else np.inf for r in reg[j]]) / 100.0
    cap = np.array([lim.get(r, (np.inf, np.inf))[1] if r else np.inf for r in reg[j]]) / 100.0
    over = np.isfinite(knee) & (s > knee) & (d < 0.25)
    if used is not None:
        over &= used
    tgt = s.copy()
    w = np.maximum(cap - knee, 1e-4)
    tgt[over] = knee[over] + w[over] * np.tanh((s[over] - knee[over]) / w[over])
    move = np.zeros_like(G); move[over] = -(s[over] - tgt[over])[:, None] * BN[j[over]]
    # spread: every point near a moved point moves the same (layers keep their order); limited to the limited regions
    sm = spatial_smooth(G, move, radius)
    lim_any = np.isfinite(knee) & (d < 0.25)
    sm[~lim_any] = 0
    G2 = G + sm
    st = dict(points_over=int(over.sum()), max_gap_before_cm=round(100 * float(s[over].max()) if over.any() else 0, 1),
              mean_move_mm=round(1000 * float(np.linalg.norm(sm[over], axis=1).mean()) if over.any() else 0, 1))
    if log:
        log("ease: %d oversized points taken in (largest gap %.1f cm, mean move %.1f mm)" % (st["points_over"], st["max_gap_before_cm"], st["mean_move_mm"]))
    return G2, st


# ----------------------------------------------------------------------------------------------------- slice-wise version
TUBES = [("upperarm_{s}", "lowerarm_{s}", "upperarm"), ("lowerarm_{s}", "hand_{s}", "lowerarm"),
         ("thigh_{s}", "calf_{s}", "thigh"), ("calf_{s}", "foot_{s}", "calf")]


def _family(names, pre):
    return np.char.startswith(names, pre)


def tighten_tubes(G, F, body, WI, WV, gtype="suit", used=None, limits=None, nbins=12, log=print):
    """Oversized sleeves, legs and torso taken in slice by slice: every slice is scaled evenly around its bone (sleeves, legs) or
    around the body's own centre at that height (torso). The shape, folds and layer order stay exactly as designed; only the
    size changes, smoothly along the limb. Scale factors are never below 0.7 and fade to 1 at the shoulders and hips."""
    from garmentfit.core.weightrules import dominant
    lim = limits or LIMITS.get(gtype, LIMITS["suit"])
    G = G.copy(); bn_body = np.array(body.bones)[dominant(body)].astype(str)
    k = np.argmax(np.where(WI >= 0, WV, -1), axis=1); dom = np.array(body.bones)[np.maximum(WI[np.arange(len(k)), k], 0)].astype(str)
    if used is None:
        used = np.zeros(len(G), bool); used[np.unique(F)] = True
    bix = {n: i for i, n in enumerate(body.bones)}; P = lambda n: body.rest[bix[n]][:3, 3]
    report = {}
    for a_, b_, key in TUBES:
        if lim.get(key) is None:
            continue
        knee, cap = [x / 100.0 for x in lim[key]]
        for s in "lr":
            a, b = a_.format(s=s), b_.format(s=s)
            if a not in bix or b not in bix:
                continue
            p0, p1 = P(a), P(b); ax = p1 - p0; L = np.linalg.norm(ax); ax = ax / L
            pre = key if key != "calf" else "calf"
            cm = used & _family(dom, pre) & np.char.endswith(dom, "_" + s)
            sm = _family(bn_body, pre) & np.char.endswith(bn_body, "_" + s)
            if cm.sum() < 50 or sm.sum() < 20:
                continue

            def tr(X):
                t = (X - p0) @ ax / L; rad = (X - p0) - np.outer(t * L, ax); return t, rad, np.linalg.norm(rad, axis=1)
            tc, radc, rc = tr(G[cm]); ts, _, rs = tr(body.verts[sm])
            edges = np.linspace(0, 1, nbins + 1); mids = 0.5 * (edges[1:] + edges[:-1]); f = np.ones(nbins)
            for i in range(nbins):
                mc = (tc >= edges[i]) & (tc < edges[i + 1]); ms = (ts >= edges[i]) & (ts < edges[i + 1])
                if mc.sum() < 10 or ms.sum() < 5:
                    continue
                skin = np.percentile(rs[ms], 75); gap = np.median(rc[mc]) - skin
                if gap > knee:
                    w = max(cap - knee, 1e-3); want = knee + w * np.tanh((gap - knee) / w)
                    f[i] = max(0.7, (skin + want) / max(np.median(rc[mc]), 1e-4))
            f = np.convolve(np.r_[f[0], f, f[-1]], [0.25, 0.5, 0.25], mode="valid")
            fade = np.clip((tc + 0.05) / 0.12, 0, 1) if key in ("upperarm", "thigh") else np.ones(len(tc))   # no seam at shoulder / hip
            fp = 1 - (1 - np.interp(tc, mids, f)) * fade
            idx = np.where(cm)[0]
            G[idx] = p0 + np.outer(tc * L, ax) + radc * fp[:, None]
            report["%s_%s" % (key, s)] = round(float(f.min()), 3)
    # torso: per height, scale around the body's centre at that height (x and y separately, so a deep chest is not narrowed)
    for key, pre in (("chest", ("spine_04", "spine_05")), ("waist", ("spine_01", "spine_02", "spine_03")), ("hips", ("pelvis",))):
        if lim.get(key) is None:
            continue
        knee, cap = [x / 100.0 for x in lim[key]]
        cm = used & np.any([_family(dom, p) for p in pre], axis=0); sm = np.any([_family(bn_body, p) for p in pre], axis=0)
        if cm.sum() < 100:
            continue
        ztop = min(G[cm, 2].max(), body.rest[{n: i for i, n in enumerate(body.bones)}["neck_01"]][2, 3] - 0.10) if "neck_01" in body.bones else G[cm, 2].max()
        cm &= G[:, 2] < ztop + 0.04          # the collar and lapels above the chest keep their own size
        if cm.sum() < 100:
            continue
        zs = np.linspace(G[cm, 2].min(), ztop, 8); fz = np.ones(len(zs))
        for i, z in enumerate(zs):
            mc = cm & (np.abs(G[:, 2] - z) < 0.03); ms = sm & (np.abs(body.verts[:, 2] - z) < 0.03)
            if mc.sum() < 30 or ms.sum() < 10:
                continue
            c = body.verts[ms, :2].mean(0)
            rcl = np.linalg.norm(G[mc, :2] - c, axis=1); rsk = np.linalg.norm(body.verts[ms, :2] - c, axis=1)
            gap = np.median(rcl) - np.median(rsk)
            if gap > knee:
                w = max(cap - knee, 1e-3); want = knee + w * np.tanh((gap - knee) / w)
                fz[i] = max(0.8, (np.median(rsk) + want) / np.median(rcl))
        if fz.min() < 0.999:
            idx = np.where(cm)[0]
            # centre per point from the body slice at its height
            cz = np.array([body.verts[sm & (np.abs(body.verts[:, 2] - z) < 0.03), :2].mean(0) if (sm & (np.abs(body.verts[:, 2] - z) < 0.03)).sum() > 5 else [0, 0] for z in zs])
            fp = np.interp(G[idx, 2], zs, fz); fp = np.where(G[idx, 2] > ztop, 1 - (1 - fp) * np.clip((ztop + 0.04 - G[idx, 2]) / 0.04, 0, 1), fp); cx = np.interp(G[idx, 2], zs, cz[:, 0]); cy = np.interp(G[idx, 2], zs, cz[:, 1])
            G[idx, 0] = cx + (G[idx, 0] - cx) * fp; G[idx, 1] = cy + (G[idx, 1] - cy) * fp
            report[key] = round(float(fz.min()), 3)
    if log:
        log("ease (slices): smallest scale per part %s" % report)
    return G, report


def tighten_shoulders(G, F, body, used=None, knee_cm=2.0, cap_cm=3.2, zone_cm=16.0, radius=0.06, log=print):
    """Puffy shoulder caps (AI suits): points within `zone_cm` of each shoulder joint, whose nearest skin is upper-arm or
    clavicle skin, are drawn toward that skin when the gap is over `knee_cm`; the move is averaged over 6 cm twice, so the
    shoulder keeps its round shape and the lapels / layers move together."""
    from scipy.spatial import cKDTree
    from garmentfit.core import qa
    from garmentfit.core.fitgates import spatial_smooth
    from garmentfit.core.weightrules import dominant
    bix = {n: i for i, n in enumerate(body.bones)}
    bn = np.array(body.bones)[dominant(body)].astype(str)
    skin_ok = np.char.startswith(bn, "upperarm") | np.char.startswith(bn, "clavicle")
    BV = body.verts; BN = qa.mesh_normals(BV, body.faces)
    d, j = cKDTree(BV).query(G)
    s = np.einsum("ij,ij->i", G - BV[j], BN[j])
    zone = np.zeros(len(G), bool)
    for sd in "lr":
        if "upperarm_" + sd in bix:
            zone |= np.linalg.norm(G - body.rest[bix["upperarm_" + sd]][:3, 3], axis=1) < zone_cm / 100
    knee, cap = knee_cm / 100, cap_cm / 100
    over = zone & skin_ok[j] & (s > knee) & (d < 0.2)
    if used is not None:
        over &= used
    if not over.any():
        return G, dict(points_over=0)
    w = cap - knee; tgt = knee + w * np.tanh((s[over] - knee) / w)
    move = np.zeros_like(G); move[over] = -(s[over] - tgt)[:, None] * BN[j[over]]
    near = zone | (cKDTree(G[over]).query(G)[0] < radius)
    sm = spatial_smooth(G, move, radius, sample=np.where(near)[0])
    sm = spatial_smooth(G, sm, radius, sample=np.where(near)[0])
    sm[~near] = 0
    if log:
        log("ease (shoulders): %d puffy points, largest gap %.1f cm, largest move %.1f cm" % (over.sum(), 100 * s[over].max(), 100 * np.linalg.norm(sm, axis=1).max()))
    return G + sm, dict(points_over=int(over.sum()))
