"""Weight rules that every writer applies before the FBX is written.

arm_guard: only sleeves (and gloves, cuffs, bracelets) may follow the arms. A skirt, cape or coat hem that lies next to the hands
in the A-pose picks up hand / forearm weights from the nearby skin and flies off when the arms move in the idle (Marigo's skirt,
three times). Cloth may keep arm weights only where the nearest skin is arm skin AND the cloth is joined (along its own edges,
through arm-near points) to cloth at the shoulder, or the whole cloth piece is arm cloth (a glove). Everything else loses its arm
weights; they are refilled from the nearest non-arm skin and smoothed into the neighbours.

restrict: only a named set of bones (headwear: head, neck, spine, clavicles).
"""
from __future__ import annotations

import numpy as np

ARM_PREFIX = ("upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky", "elbow", "wrist")
HEADWEAR_BONES = ("head", "neck_01", "neck_02", "spine_03", "spine_04", "spine_05", "clavicle_l", "clavicle_r")


def is_arm(name: str) -> bool:
    n = name.lower()
    return n.startswith(ARM_PREFIX) or n.startswith("cc_base_l_") and any(k in n for k in ("arm", "hand", "elbow", "finger")) or \
        n.startswith("cc_base_r_") and any(k in n for k in ("arm", "hand", "elbow", "finger"))


def dominant(body):
    """the bone with the largest weight at each body vertex (slot 0 is not always the largest)"""
    k = np.argmax(np.where(body.w_idx >= 0, body.w_val, -1), axis=1)
    return body.w_idx[np.arange(len(k)), k]


def _adjacency(n, F):
    import scipy.sparse as sp
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    return ((A + A.T) > 0).astype(np.float32)


def _components(A, mask=None):
    from scipy.sparse.csgraph import connected_components
    if mask is not None:
        idx = np.where(mask)[0]; sub = A[idx][:, idx]
        _, lab = connected_components(sub, directed=False)
        out = -np.ones(A.shape[0], int); out[idx] = lab
        return out
    return connected_components(A, directed=False)[1]


def _dense(WI, WV, nb):
    D = np.zeros((len(WI), nb), np.float32)
    for k in range(WI.shape[1]):
        ok = (WI[:, k] >= 0) & (WV[:, k] > 0)
        np.add.at(D, (np.where(ok)[0], WI[ok, k]), WV[ok, k])
    return D


def _sparse(D, K):
    order = np.argsort(-D, axis=1)[:, :K]
    WV = np.take_along_axis(D, order, 1); WI = order.astype(np.int32)
    WI[WV <= 0] = -1; WV = np.where(WV > 0, WV, 0)
    s = WV.sum(1, keepdims=True); WV = np.where(s > 0, WV / np.maximum(s, 1e-9), WV)
    return WI, WV.astype(np.float32)


def arm_mask(body, V, F, near_cm=20.0):
    """bool per cloth vertex: may follow the arms."""
    from scipy.spatial import cKDTree
    arm_b = np.array([is_arm(n) for n in body.bones])
    dom = dominant(body)
    skin_arm = arm_b[np.maximum(dom, 0)] & (dom >= 0)
    d, j = cKDTree(body.verts).query(V)
    near = skin_arm[j] & (d < near_cm / 100.0)
    if not near.any():
        return near
    bix = {n: i for i, n in enumerate(body.bones)}
    seeds = np.zeros(len(V), bool)
    for s in "lr":
        if "upperarm_" + s in bix:
            sh = body.rest[bix["upperarm_" + s]][:3, 3]
            seeds |= near & (np.linalg.norm(V - sh, axis=1) < 0.15)
    A = _adjacency(len(V), F)
    lab = _components(A, near)
    ok_lab = set(np.unique(lab[seeds & (lab >= 0)]))
    allowed = near & np.isin(lab, list(ok_lab))
    piece = _components(A)                         # whole cloth pieces that are all arm cloth (gloves, cuffs, bracelets)
    for pc in np.unique(piece[near & ~allowed]):
        m = piece == pc
        if near[m].mean() > 0.95:
            allowed |= m
    return allowed


def arm_guard(body, V, F, WI, WV, near_cm=20.0, smooth=3, log=None):
    """Returns WI, WV, info. Arm weights survive only on sleeve / glove cloth."""
    from scipy.spatial import cKDTree
    WI = np.asarray(WI); WV = np.asarray(WV, np.float32); K = WI.shape[1]
    arm_b = np.array([is_arm(n) for n in body.bones]); nb = len(body.bones)
    has_arm = ((WI >= 0) & (WV > 1e-4) & arm_b[np.maximum(WI, 0)]).any(1)
    allowed = arm_mask(body, V, F, near_cm)
    # the shoulders, chest and the sides under the armpit keep their blend with the upper arm (jackets deform there); only cloth
    # below the waist that is not sleeve cloth is guarded
    bix = {n: i for i, n in enumerate(body.bones)}
    zl = body.rest[bix["spine_02"]][2, 3] if "spine_02" in bix else np.inf      # the waist
    import os as _os
    if _os.environ.get("ARM_GUARD_MAXD"):   # 15 Nov (cape officials): the cape's sides hang within 20 cm of the forearm skin, so they
        def _seg(X, a, b):                  # counted as sleeve cloth and broke into stair-steps when the arms came down in the idle.
            ab = b - a; u = np.clip(((X - a) @ ab) / (ab @ ab), 0, 1); return np.linalg.norm(X - (a + np.outer(u, ab)), axis=1)
        dl = np.full(len(V), np.inf)        # below the waist, only cloth this near the arm bone line (upperarm-lowerarm-hand) is sleeve
        for s in "lr":
            if all(n + "_" + s in bix for n in ("upperarm", "lowerarm", "hand")):
                U, L, H = [body.rest[bix[n + "_" + s]][:3, 3] for n in ("upperarm", "lowerarm", "hand")]
                dl = np.minimum(dl, np.minimum(_seg(V, U, L), _seg(V, L, H)))
        ztop = zl                           # ARM_GUARD_BELOW_SH (m): also above the waist, up to this far below the shoulder joints
        if _os.environ.get("ARM_GUARD_BELOW_SH") and "upperarm_l" in bix:   # (the cape behind the elbows made spiky flaps)
            ztop = max(zl, body.rest[bix["upperarm_l"]][2, 3] - float(_os.environ["ARM_GUARD_BELOW_SH"]))
        mdu = float(_os.environ.get("ARM_GUARD_MAXD_UP", _os.environ["ARM_GUARD_MAXD"]))   # above the waist the puffy sleeves are
        far = ((V[:, 2] < zl) & (dl > float(_os.environ["ARM_GUARD_MAXD"]))) | ((V[:, 2] >= zl) & (V[:, 2] < ztop) & (dl > mdu))  # wider
        if log:
            log("arm guard: %d cloth points below %.2f m farther than %.0f cm from the arm bones are not sleeve cloth" % (int((allowed & far).sum()), ztop, 100 * float(_os.environ["ARM_GUARD_MAXD"])))
        allowed = allowed & ~far
        if _os.environ.get("ARM_GUARD_LAYER"):   # 16 Nov (cape shards at the elbows): an outer layer is not sleeve. From the nearest point
            import trimesh as _tm                # on the arm bone line, a ray through the cloth point: another cloth surface more than
            _gap = float(_os.environ["ARM_GUARD_LAYER"])   # _gap metres nearer the arm = this point lies over the sleeve (cape) -> no arm weights
            cand = np.where(allowed & (V[:, 2] >= zl))[0]; outer = np.zeros(len(V), bool)
            if len(cand):
                best = None
                for s in "lr":
                    if not all(n + "_" + s in bix for n in ("upperarm", "lowerarm", "hand")): continue
                    U, L, H = [body.rest[bix[n + "_" + s]][:3, 3] for n in ("upperarm", "lowerarm", "hand")]
                    for a_, b_ in ((U, L), (L, H)):
                        ab = b_ - a_; u_ = np.clip(((V[cand] - a_) @ ab) / (ab @ ab), 0, 1); P_ = a_ + np.outer(u_, ab); d_ = np.linalg.norm(V[cand] - P_, axis=1)
                        if best is None: best = (d_, P_)
                        else: k_ = d_ < best[0]; best[0][k_] = d_[k_]; best[1][k_] = P_[k_]
                dist, org = best; dr = (V[cand] - org) / np.maximum(dist, 1e-9)[:, None]
                locs, ri, _ = _tm.Trimesh(V, F, process=False).ray.intersects_location(org, dr, multiple_hits=True)
                if len(ri):
                    dh = np.linalg.norm(locs - org[ri], axis=1); inner = dh < dist[ri] - _gap
                    outer[cand[np.unique(ri[inner])]] = True
            if log: log("arm guard: %d cloth points lie over another layer (cape over the sleeve): no arm weights" % int(outer.sum()))
            allowed = allowed & ~outer; far = far | outer
        bad = has_arm & ~allowed & ((V[:, 2] < zl) | far)
    else:
        bad = has_arm & ~allowed & (V[:, 2] < zl)
    info = dict(arm_weighted=int(has_arm.sum()), stripped=int(bad.sum()), sleeve_points=int(allowed.sum()))
    if not bad.any():
        if log:
            log("arm guard: %d points follow the arms, all on sleeve cloth" % info["arm_weighted"])
        return WI, WV, info
    D = _dense(WI, WV, nb)
    D[np.ix_(bad, arm_b)] = 0
    empty = bad & (D.sum(1) < 0.05)
    if empty.any():                              # refill from the nearest skin that is not arm skin
        dom = dominant(body); non = ~(arm_b[np.maximum(dom, 0)] & (dom >= 0))
        idx = np.where(non)[0]; _, j = cKDTree(body.verts[idx]).query(V[empty])
        Bd = _dense(body.w_idx[idx[j]], body.w_val[idx[j]], nb); Bd[:, arm_b] = 0
        D[empty] = Bd
    s = D.sum(1, keepdims=True); D = np.where(s > 0, D / np.maximum(s, 1e-9), D)
    if smooth:                                   # blend the changed points with their neighbours (no seam in the cloth)
        A = _adjacency(len(V), F); deg = np.asarray(A.sum(1)).ravel() + 1e-9
        region = bad.copy()
        for _ in range(2):
            region |= np.asarray(A @ region.astype(np.float32)).ravel() > 0
        region &= ~allowed
        for _ in range(smooth):
            Dn = (A @ D) / deg[:, None]
            D[region] = 0.5 * D[region] + 0.5 * Dn[region]
            D[np.ix_(region, arm_b)] = 0
        s = D.sum(1, keepdims=True); D = np.where(s > 0, D / np.maximum(s, 1e-9), D)
    WI2, WV2 = _sparse(D, K)
    if log:
        log("arm guard: %d cloth points lost their arm weights (not sleeve cloth); %d sleeve points keep them" % (info["stripped"], info["sleeve_points"]))
    return WI2, WV2, info


def restrict(body, V, WI, WV, allowed_names=HEADWEAR_BONES, log=None):
    """Only these bones; the rest of each vertex's weight moves to the nearest allowed ancestor."""
    bix = {n: i for i, n in enumerate(body.bones)}; ok = {bix[n] for n in allowed_names if n in bix}
    if not ok:
        return WI, WV
    nb = len(body.bones); D = _dense(np.asarray(WI), np.asarray(WV, np.float32), nb); moved = 0
    for b in range(nb):
        if b in ok or not D[:, b].any():
            continue
        a = b
        while a >= 0 and a not in ok:
            a = body.parents[a]
        if a < 0:
            a = bix.get("spine_05", next(iter(ok)))
        D[:, a] += D[:, b]; moved += int((D[:, b] > 0).sum()); D[:, b] = 0
    if log:
        log("bone limit: %d weights moved onto %s" % (moved, ", ".join(n for n in allowed_names if n in bix)))
    return _sparse(D, np.asarray(WI).shape[1])


def drag(body, V, WI, WV, arm_ok=None, cm=1.0):
    """Cloth points below the waist that move more than `cm` when only the arms move (arms forward / arms down). Sleeve cloth
    (arm_ok) is excluded. Returns (count, share %)."""
    from garmentfit.core import qa
    bix = {n: i for i, n in enumerate(body.bones)}
    zc = body.rest[bix["spine_01"]][2, 3] if "spine_01" in bix else np.median(V[:, 2])
    low = V[:, 2] < zc
    if arm_ok is not None:
        low &= ~arm_ok
    if not low.any():
        return 0, 0.0
    worst = np.zeros(int(low.sum()))
    for pn in ("arms_forward", "arms_down"):
        pose = {k: v for k, v in qa.POSES[pn].items() if is_arm(k)}
        G2 = qa.skin(qa.fk(body, pose), V[low], np.asarray(WI)[low], np.asarray(WV)[low])
        worst = np.maximum(worst, np.linalg.norm(G2 - V[low], axis=1))
    n = int((worst > cm / 100.0).sum())
    return n, 100.0 * n / max(1, len(V))


def remap_to_body(piece, body):
    """dense (n, len(body.bones)) weights of a skinned piece on its own skeleton, bones missing from the body moved to their
    nearest ancestor that the body has (MetaHuman face FACIAL_* bones -> neck / head)"""
    bix = {n: i for i, n in enumerate(body.bones)}
    tgt = np.zeros(len(piece.bones), int)
    for i, n in enumerate(piece.bones):
        j = i
        while j >= 0 and piece.bones[j] not in bix:
            j = piece.parents[j]
        tgt[i] = bix[piece.bones[j]] if j >= 0 else bix.get("head", 0)
    D = np.zeros((len(piece.verts), len(body.bones)), np.float32)
    for k in range(piece.w_idx.shape[1]):
        ok = (piece.w_idx[:, k] >= 0) & (piece.w_val[:, k] > 0)
        np.add.at(D, (np.where(ok)[0], tgt[piece.w_idx[ok, k]]), piece.w_val[ok, k])
    s = D.sum(1, keepdims=True); return np.where(s > 0, D / np.maximum(s, 1e-9), D)


def follow_skin(body, G, F, WI, WV, skin_V, skin_D, near_cm=4.0, full_cm=2.0, zmin=None, smooth=3, log=None):
    """Cloth near this skin (collar near the face-mesh neck, cuffs near wrists ...) takes the skin's own weights, so it moves with
    the skin in any animation: full copy within `full_cm`, fading out by `near_cm`; only above `zmin` when given."""
    from scipy.spatial import cKDTree
    WI = np.asarray(WI); K = WI.shape[1]; nb = len(body.bones)
    d, j = cKDTree(skin_V).query(G)
    b = np.clip((near_cm / 100 - d) / max((near_cm - full_cm) / 100, 1e-4), 0, 1)
    if zmin is not None:
        b *= np.clip((G[:, 2] - zmin) / 0.03, 0, 1)
    if not (b > 0).any():
        return WI, np.asarray(WV), 0
    D = _dense(WI, np.asarray(WV, np.float32), nb)
    D = D * (1 - b[:, None]) + skin_D[j] * b[:, None]
    if smooth:
        A = _adjacency(len(G), F); deg = np.asarray(A.sum(1)).ravel() + 1e-9
        reg = b > 0
        for _ in range(2):
            reg |= np.asarray(A @ reg.astype(np.float32)).ravel() > 0
        for _ in range(smooth):
            Dn = (A @ D) / deg[:, None]; D[reg] = 0.5 * D[reg] + 0.5 * Dn[reg]
    WI2, WV2 = _sparse(D, K)
    n = int((b > 0.5).sum())
    if log:
        log("follow skin: %d cloth points move exactly with the skin under them" % n)
    return WI2, WV2, n


def _welded(V, F, unit=1.0):
    """render meshes are split at UV seams: weld coincident points (0.1 mm) so pieces and smoothing cross the seams"""
    key = np.round(V / (1e-4 * unit)).astype(np.int64)
    _, wid = np.unique(key, axis=0, return_inverse=True); wid = wid.ravel()
    return wid, F if F is None else wid[F]


def skirt_pieces(V, F, rest, bones, unit=1.0):
    """11 Dec (caftan robe split between the legs): which cloth pieces wrap BOTH legs (skirts, robes, coat tails).
    A piece is skirt-like if it has cloth on the centre line (|x| < 3 cm) between the knees and the crotch, where trousers
    have none. Returns a bool mask over the vertices."""
    bix = {n: i for i, n in enumerate(bones)}
    wid, Fw = _welded(V, F, unit); A = _adjacency(wid.max() + 1, Fw); piece = _components(A)[wid]
    zc = rest[bix["thigh_l"]][2] - 0.08 * unit; zk = rest[bix["calf_l"]][2] + 0.05 * unit
    cen = (np.abs(V[:, 0]) < 0.03 * unit) & (V[:, 2] < zc) & (V[:, 2] > zk)
    out = np.zeros(len(V), bool)
    for pc in np.unique(piece[cen]):
        out |= piece == pc
    return out, piece


def leg_guard(V, F, D, rest, bones, unit=1.0, smooth=6, log=None, skin_d=None, near_cm=(1.5, 5.0)):
    """11 Dec: skirt-like pieces below the hips follow pelvis + both thighs, blended by side, never one leg or a calf.
    D: dense weights (n x bones). rest: bone positions (bones x 3). Returns new D and the changed mask."""
    bix = {n: i for i, n in enumerate(bones)}; low = [b.lower() for b in bones]
    legb = np.array([any(k in n for k in ("thigh", "calf", "foot", "ball")) for n in low])
    sk, piece = skirt_pieces(V, F, rest, bones, unit)
    zh = rest[bix["pelvis"]][2] + 0.03 * unit; zl = rest[bix["calf_l"]][2]
    m = sk & (V[:, 2] < zh)
    xl = rest[bix["thigh_l"]][0]; xr = rest[bix["thigh_r"]][0]; mid = 0.5 * (xl + xr); half = 0.5 * abs(xl - xr) + 0.04 * unit
    s = np.clip((V[:, 0] - (mid - half)) / (2 * half), 0, 1); s = s * s * (3 - 2 * s)
    if xl < xr: s = 1 - s                       # s = share of the LEFT thigh
    h = np.clip((zh - V[:, 2]) / max(zh - zl, 1e-6), 0, 1)
    wp = 0.6 * (1 - h) + 0.2                    # more pelvis near the waist, still 20 % at the hem so the robe stays one piece
    T = np.zeros_like(D); T[:, bix["pelvis"]] = wp; T[:, bix["thigh_l"]] = (1 - wp) * s; T[:, bix["thigh_r"]] = (1 - wp) * (1 - s)
    a = np.clip((zh - V[:, 2]) / (0.10 * unit), 0, 1)[:, None]   # fade in over 10 cm below the hip line
    if skin_d is not None:                      # cloth lying on the leg (trousers, shoes stitched to the robe) keeps its own leg;
        lo, hi = near_cm[0] * unit / 100, near_cm[1] * unit / 100   # hands over smoothly as the robe leaves the body
        a = a * np.clip((skin_d - lo) / (hi - lo), 0, 1)[:, None]
    keep = D.copy(); keep[:, legb] = 0; keep[:, bix["pelvis"]] = 0  # upper-body weights (sash knots, sleeves resting on it) are kept
    up = keep.sum(1, keepdims=True)
    tgt = keep + T * np.maximum(1 - up, 0)
    if "foot_l" in bix:                          # shoes and ankles always keep their own foot
        a = a * (V[:, 2] > rest[bix["foot_l"]][2] + 0.08 * unit)[:, None]
    m = m & (a[:, 0] > 0)                       # only cloth that actually changes (shoes / trousers on the leg are left exactly as they were)
    D2 = D.copy(); D2[m] = (1 - a[m]) * D[m] + a[m] * tgt[m]
    wid, Fw = _welded(V, F, unit); nw = wid.max() + 1
    import scipy.sparse as sp
    P = sp.csr_matrix((np.ones(len(V)), (wid, np.arange(len(V)))), shape=(nw, len(V)))   # welded point <- its copies
    cnt = np.maximum(np.asarray(P.sum(1)).ravel(), 1)
    A = _adjacency(nw, Fw); deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    mw = (P @ m.astype(np.float32)) > 0; skw = (P @ sk.astype(np.float32)) > 0
    regw = mw
    Dw = (P @ D2) / cnt[:, None]
    for _ in range(smooth):
        S = (A @ Dw) / deg[:, None]; Dw[regw] = 0.5 * Dw[regw] + 0.5 * S[regw]
    reg = regw[wid]; D2[reg] = Dw[wid][reg]          # seam copies get identical weights
    D2 = D2 / np.maximum(D2.sum(1, keepdims=True), 1e-9)
    if log: log("leg guard: %d points on %d skirt-like pieces now follow pelvis + both thighs" % (int(m.sum()), len(np.unique(piece[sk]))))
    return D2, reg


def neck_cap(D, bones, cap=0.4, into="spine_05"):
    """11 Dec (collar dragged up when the head tilts back): at most `cap` neck/head weight on cloth; the rest goes to the upper spine."""
    bix = {n: i for i, n in enumerate(bones)}
    nk = np.array([("neck" in b.lower() or "head" in b.lower()) for b in bones])
    tot = D[:, nk].sum(1); over = tot > cap
    D2 = D.copy()
    if over.any():
        f = (cap / tot[over])[:, None]; moved = tot[over] - cap
        D2[np.ix_(over, nk)] *= f; D2[over, bix[into]] += moved
    return D2, over


def sleeve_guard(V, F, D, rest, bones, body_v, body_arm, unit=1.0, torso_cm=(3.0, 7.0), smooth=4, log=None):
    """11 Dec (caftan sleeve stretched into a 'wing' from cuff to waist): cloth that is nearer the arm bone line than the spine AND
    hangs off the torso (more than torso_cm from any non-arm skin) belongs to the sleeve: its spine / pelvis / leg weight moves to
    the arm bone it lies along (upper arm or forearm). The robe's side panel lying on the ribs keeps its body weights.
    body_v: body skin points, body_arm: bool per body point (its dominant bone is an arm bone)."""
    from scipy.spatial import cKDTree
    bix = {n: i for i, n in enumerate(bones)}; low = [b.lower() for b in bones]
    bodyb = np.array([any(k in n for k in ("spine", "pelvis", "thigh", "calf", "foot", "ball")) for n in low])
    def seg(P, a, b):
        ab = b - a; t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1); return np.linalg.norm(P - (a + t[:, None] * ab), axis=1), t
    ds, _ = seg(V, rest[bix["pelvis"]], rest[bix["neck_01"]])
    dt, _ = cKDTree(body_v[~body_arm]).query(V)
    lo, hi = torso_cm[0] * unit / 100, torso_cm[1] * unit / 100
    off = np.clip((dt - lo) / (hi - lo), 0, 1)
    D2 = D.copy(); moved = np.zeros(len(V), bool)
    for s in "lr":
        if not all(n + "_" + s in bix for n in ("upperarm", "lowerarm", "hand")): continue
        U, L, H = (rest[bix[n + "_" + s]] for n in ("upperarm", "lowerarm", "hand"))
        du, tu = seg(V, U, L); dl, _ = seg(V, L, H)
        cand = (np.sign(V[:, 0]) == np.sign(U[0])) & (np.minimum(du, dl) < ds) & ~((tu < 0.08) & (du <= dl)) & (off > 0)
        tgt = np.where(dl < du, bix["lowerarm_" + s], bix["upperarm_" + s])
        amt = D2[:, bodyb].sum(1) * off
        c = cand & (amt > 1e-3)
        D2[np.ix_(c, bodyb)] *= (1 - off[c])[:, None]
        D2[np.where(c)[0], tgt[c]] += amt[c]; moved |= c
    wid, Fw = _welded(V, F, unit); nw = wid.max() + 1
    import scipy.sparse as sp
    P = sp.csr_matrix((np.ones(len(V)), (wid, np.arange(len(V)))), shape=(nw, len(V))); cnt = np.maximum(np.asarray(P.sum(1)).ravel(), 1)
    A = _adjacency(nw, Fw); deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    mw = (P @ moved.astype(np.float32)) > 0; Dw = (P @ D2) / cnt[:, None]
    for _ in range(smooth):
        S = (A @ Dw) / deg[:, None]; Dw[mw] = 0.5 * Dw[mw] + 0.5 * S[mw]
    reg = mw[wid]; D2[reg] = Dw[wid][reg]
    D2 = D2 / np.maximum(D2.sum(1, keepdims=True), 1e-9)
    if log: log("sleeve guard: %d hanging sleeve points now follow the arm" % int(moved.sum()))
    return D2, moved
