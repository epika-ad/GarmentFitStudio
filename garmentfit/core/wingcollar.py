"""Wing collar (about 1912): a stiff white stand collar right round the neck, with its two front top corners folded down and out
into small "wings" beside the tie knot.

The collar is built once per man around his own neck (MetaHuman face mesh, which holds the neck skin), as a closed 3 mm shell,
in the coordinates of his neck_01 bone at bind pose. In Unreal it is a static mesh attached rigidly to the body's neck_01 socket,
the way a starched collar sits.

Fit space: metres, Z up, the character faces -Y (garmentfit.io.fbx_read).
"""
from __future__ import annotations

import numpy as np

FRONT = np.array([0.0, -1.0, 0.0])


def neck_frame(face, neck_bone="neck_01", head_bone="head"):
    """Origin and axes for the collar: up along neck_01 -> head, front = -Y made square to it."""
    names = [n.name for n in face.nodes] if face.nodes else list(face.bones)
    T = np.asarray(face.to_fit)
    pos = {n.name: (T @ n.world)[:3, 3] for n in face.nodes} if face.nodes else {b: face.rest[i][:3, 3] for i, b in enumerate(face.bones)}
    n1, hd = pos[neck_bone], pos[head_bone]
    up = hd - n1; up /= np.linalg.norm(up)
    f = FRONT - up * (FRONT @ up); f /= np.linalg.norm(f)
    r = np.cross(f, up)                                   # character's left (+X) when facing -Y
    return dict(origin=n1, up=up, front=f, side=r, names=names, pos=pos)


def to_local(P, fr):
    d = P - fr["origin"]
    return np.stack([d @ fr["side"], d @ fr["front"], d @ fr["up"]], 1)   # x = side, y = front, z = up


def from_local(Q, fr):
    return fr["origin"] + Q[:, :1] * fr["side"] + Q[:, 1:2] * fr["front"] + Q[:, 2:3] * fr["up"]


def neck_section(Lq, z, band=0.008, n_ang=36, ring=1.0):
    """Neck radius by angle at height z (local frame): max radius of skin points in a thin slice, per angle bin (front = angle 0)."""
    m = np.abs(Lq[:, 2] - z) < band
    P = Lq[m]
    if len(P) < 20:
        return None
    ang = np.arctan2(P[:, 0], P[:, 1])                       # 0 at the front, + toward the character's left
    rad = np.hypot(P[:, 0], P[:, 1])
    bins = np.linspace(-np.pi, np.pi, n_ang + 1)
    out = np.full(n_ang, np.nan)
    idx = np.clip(np.digitize(ang, bins) - 1, 0, n_ang - 1)
    for k in range(n_ang):
        s = rad[idx == k]
        if len(s):
            out[k] = s[s <= s.min() + ring].max()      # the innermost skin ring only (not the jaw or chin in front of the neck)
    a = 0.5 * (bins[1:] + bins[:-1])
    return a, out                                              # NaN where this slice has no skin in that direction


def fit_ellipse_radius(a, r, smooth=5):
    """Smooth closed radius curve (low-order Fourier series, so the collar is a clean starched shape, not a copy of the skin)."""
    A = np.stack([np.ones_like(a)] + [f(k * a) for k in range(1, smooth + 1) for f in (np.cos, np.sin)], 1)
    c, *_ = np.linalg.lstsq(A, r, rcond=None)
    return lambda t: np.stack([np.ones_like(t)] + [f(k * t) for k in range(1, smooth + 1) for f in (np.cos, np.sin)], -1) @ c


def thick_sheet(P, N, t, rim=5):
    """Closed solid from a mid-surface grid P (nu, nv, 3) with unit outward normals N: two faces t apart joined by a half-round
    rim all along the edge (rounded edges, no hard corners). Returns V, F (outward winding), UV (arc length in metres)."""
    nu, nv = P.shape[:2]
    Tu = np.gradient(P, axis=0); Tv = np.gradient(P, axis=1)
    Tu /= np.linalg.norm(Tu, axis=2, keepdims=True) + 1e-12; Tv /= np.linalg.norm(Tv, axis=2, keepdims=True) + 1e-12
    su = np.concatenate([np.zeros((1, nv)), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), 0)], 0)
    sv = np.concatenate([np.zeros((nu, 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1)
    UVg = np.stack([su, sv], 2)

    def gid(i, j):
        return i * nv + j
    V = [(P + N * t / 2).reshape(-1, 3), (P - N * t / 2).reshape(-1, 3)]; UV = [UVg.reshape(-1, 2), UVg.reshape(-1, 2)]
    no = nu * nv
    loop = [(i, 0) for i in range(nu)] + [(nu - 1, j) for j in range(1, nv)] + [(i, nv - 1) for i in range(nu - 2, -1, -1)] + \
           [(0, j) for j in range(nv - 2, 0, -1)]
    E = []
    for i, j in loop:
        e = np.zeros(3)
        if j == 0:
            e -= Tv[i, j]
        if j == nv - 1:
            e += Tv[i, j]
        if i == 0:
            e -= Tu[i, j]
        if i == nu - 1:
            e += Tu[i, j]
        e -= N[i, j] * (e @ N[i, j]); E.append(e / (np.linalg.norm(e) + 1e-12))
    E = np.array(E); Pb = np.array([P[i, j] for i, j in loop]); Nb = np.array([N[i, j] for i, j in loop])
    UVb = np.array([UVg[i, j] for i, j in loop])
    rings = [np.array([gid(i, j) for i, j in loop])]
    base = 2 * no
    for k in range(1, rim):
        ps = np.pi * k / rim
        V.append(Pb + (t / 2) * (np.cos(ps) * Nb + np.sin(ps) * E)); UV.append(UVb)
        rings.append(base + np.arange(len(loop))); base += len(loop)
    rings.append(no + rings[0])
    V = np.vstack(V); UV = np.vstack(UV)
    F, want = [], []
    for i in range(nu - 1):
        for j in range(nv - 1):
            a, b, c, d = gid(i, j), gid(i + 1, j), gid(i + 1, j + 1), gid(i, j + 1)
            n = N[i, j] + N[i + 1, j + 1]
            F += [(a, b, c), (a, c, d), (a + no, b + no, c + no), (a + no, c + no, d + no)]; want += [n, n, -n, -n]
    L = len(loop)
    for k in range(rim):
        r0, r1 = rings[k], rings[k + 1]
        c_, s_ = np.cos(np.pi * (k + 0.5) / rim), np.sin(np.pi * (k + 0.5) / rim)
        for m in range(L):
            m2 = (m + 1) % L
            w = c_ * (Nb[m] + Nb[m2]) + s_ * (E[m] + E[m2])
            F += [(r0[m], r0[m2], r1[m2]), (r0[m], r1[m2], r1[m])]; want += [w, w]
    F = np.array(F); want = np.array(want)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = (fn * want).sum(1) < 0; F[flip] = F[flip][:, ::-1]
    return V, F, UV


def _grid_normals(P, outward):
    """Unit normals of a grid surface, turned to agree with `outward` (nu, nv, 3)."""
    N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-12
    return N * np.where((N * outward).sum(2, keepdims=True) < 0, -1.0, 1.0)


def _smooth1d(a, sigma, axis):
    """Gaussian smoothing along one axis with edge padding."""
    r = max(1, int(3 * sigma)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    a = np.moveaxis(a, axis, -1)
    pad = np.concatenate([np.repeat(a[..., :1], r, -1), a, np.repeat(a[..., -1:], r, -1)], -1)
    out = np.apply_along_axis(lambda x: np.convolve(x, k, mode="valid"), -1, pad)
    return np.moveaxis(out, -1, axis)


def build(neck_pts_local, base_z, tilt, top_front=0.050, top_back=0.100, top_shape=0.6, thick=0.003, clearance=0.003, gap=0.002,
          flare_to=None, flare_h=0.015, under_pts=None, fall_floor=None, fall_min=0.008, fall_max=0.024, point_tip=(0.030, 0.046),
          point_thick=0.0025, point_fold_deg=6.0, n_u=220, n_v=18):
    """The collar mesh in the neck frame (x side, y front, z up; metres).

    A starched stand band right round the neck (bottom edge `base_z` at the back, `tilt` lower at the throat; top edge from
    `top_front` at the throat to `top_back` at the nape), closed at the throat but for a `gap`, with rounded edges.
    Over its top edge the fall folds down all the way round, like a normal shirt collar: its front ends are the points (a
    notch at the throat, tips at `point_tip` = (out from the front edge, down from the top) lying over the tie); round the
    sides and back its lower edge stays just above `fall_floor(angle)` (the jacket collar). It rests on whatever is under it
    (`under_pts`, local frame), bending as one smooth starched leaf.
    Returns (V, F, info); info["UV"] per vertex, plus the band functions the pose tests use."""
    def bottom(th):
        return base_z - tilt * (1 + np.cos(th)) / 2                                          # lowest at the front

    def top(th):
        return top_front + (top_back - top_front) * ((1 - np.cos(th)) / 2) ** top_shape

    def height(th):
        return top(th) - bottom(th)
    # ---- inner radius by angle = smooth outer envelope of the neck over the band height, plus clearance
    zs = np.linspace(base_z - tilt, top_back + 0.004, 14)
    secs = [neck_section(neck_pts_local, z) for z in zs]
    secs = [s for s in secs if s is not None]
    if not secs:
        raise ValueError("No neck skin found at the collar height.")
    a = secs[0][0]; rmax = np.nanmax(np.array([s[1] for s in secs]), 0)
    good = ~np.isnan(rmax)
    if good.sum() < len(a) // 3:
        raise ValueError("Too little neck skin found around the collar.")
    rmax = np.interp(a, a[good], rmax[good], period=2 * np.pi)
    rmax = np.maximum(rmax, rmax[::-1])                                                      # symmetric: the fuller side decides
    R = fit_ellipse_radius(a, rmax + clearance)
    lift = max(0.0, float(np.max(rmax + clearance - R(a))))

    def Rin(t):
        return R(np.abs(t)) + lift
    circ = float(np.mean(Rin(a))) * 2 * np.pi
    th0 = gap / 2 / float(Rin(np.array([0.0]))[0])                                           # front opening half-angle

    def flare(th, v):
        """extra radius near the bottom edge: the band's base widens to meet the inside of the jacket (no dark gap)."""
        if flare_to is None:
            return 0.0 * v
        k = np.clip(1 - (v - bottom(th)) / flare_h, 0, 1); k = k * k * (3 - 2 * k)
        return k * np.maximum(0.0, flare_to(np.abs(th)) - Rin(th) - thick)

    tt = np.linspace(th0, np.pi, 4000); ro = Rin(tt) + thick                                   # arc length on the outer face
    s_of = np.concatenate([[0], np.cumsum(0.5 * (ro[1:] + ro[:-1]) * np.diff(tt))])

    def th_of_u(u):
        return np.interp(u, s_of, tt)

    # ---- band: one sheet from the left front edge round the back to the right front edge
    g = np.linspace(0, 1, n_u); g = g - 0.13 * np.sin(2 * np.pi * g) / np.pi                 # denser at the front edges
    TH = th0 + (2 * np.pi - 2 * th0) * g                                                     # 0 = front, + = his left
    ath = np.minimum(TH, 2 * np.pi - TH)
    sv = np.linspace(0, 1, n_v); sv = 0.5 - 0.5 * np.cos(np.pi * sv)                         # denser at the rims
    Vb = bottom(ath)[:, None] + height(ath)[:, None] * sv[None, :]
    Rm = Rin(ath)[:, None] + thick / 2 + flare(ath[:, None], Vb)
    Pb = np.stack([Rm * np.sin(TH)[:, None], Rm * np.cos(TH)[:, None], Vb], 2)
    radial = np.stack([np.sin(TH)[:, None] * np.ones_like(Vb), np.cos(TH)[:, None] * np.ones_like(Vb), 0 * Vb], 2)
    Vband, Fband, UVband = thick_sheet(Pb, _grid_normals(Pb, radial), thick)

    # ---- the fall: the leaf folded down over the top of the stand all the way round, like a normal shirt collar. Its front
    # ends are the points (notch at the throat, tips down and out over the tie); round the sides and back its lower edge rests
    # just above the jacket collar (`fall_floor`), never shorter than fall_min. It rests on whatever is under it (`under_pts`).
    if under_pts is not None and len(under_pts):
        uth = np.arctan2(under_pts[:, 0], under_pts[:, 1]); ur = np.hypot(under_pts[:, 0], under_pts[:, 1])

    def under(th, v):
        """outer radius of what lies under the fall at (angle, height): the stand, or the tie/shirt/jacket where it stands out"""
        r = Rin(th) + thick + flare(th, v)
        if under_pts is not None and len(under_pts):
            for k in np.ndindex(np.shape(th)):
                m = (np.abs(uth - th[k]) < np.radians(4)) & (np.abs(under_pts[:, 2] - v[k]) < 0.004) & (ur < 0.16)
                if m.any():
                    r[k] = max(r[k], float(ur[m].max()))
        return r

    U = float(s_of[-1])                                                                       # front edge to nape, arc length
    uu = np.linspace(0, U, 400)
    depth = np.clip(top(th_of_u(uu)) - (fall_floor(th_of_u(uu)) - 0.003 if fall_floor else top(th_of_u(uu)) - fall_min),
                    fall_min, fall_max)
    depth = _smooth1d(depth, 12.0, 0)
    tip_u, tip_v = point_tip[0], top(th0) - point_tip[1]
    edge_v = top(th_of_u(uu)) - depth                                                         # lower edge away from the points
    blend = np.clip((uu - tip_u) / 0.030, 0, 1); blend = blend * blend * (3 - 2 * blend)
    edge_v = tip_v + (edge_v - tip_v) * blend                                                 # rises from the tip to the edge line
    nk, nw, k1 = 90, 14, 0.22                                                                 # columns per half, rows; k1: the point
    kk = np.linspace(0, 1, nk); kk = kk ** 1.15
    ww = np.concatenate([[-0.05], np.linspace(0, 1, nw - 1)])                                 # w < 0: the rounded fold over the top
    Fu = np.where(kk < k1, 0.010 * kk / k1, 0.010 + (U - 0.010) * (kk - k1) / (1 - k1))       # fold point (arc length)
    Eu = np.where(kk < k1, tip_u * kk / k1, tip_u + (U - tip_u) * (kk - k1) / (1 - k1))       # lower edge point
    notch_v = top(th0) - 0.004
    Ev = np.where(kk < k1, notch_v + (tip_v - notch_v) * kk / k1, np.interp(Eu, uu, edge_v))
    Fv = top(th_of_u(Fu))
    Uq = Fu[:, None] + (Eu - Fu)[:, None] * np.maximum(ww, 0)[None, :]
    Vq = Fv[:, None] + (Ev - Fv)[:, None] * np.maximum(ww, 0)[None, :]
    thq = th_of_u(Uq)
    dist = np.hypot(Uq - Fu[:, None], Vq - Fv[:, None])
    on_band = Rin(thq) + thick + 0.0003 + point_thick / 2
    base_r = on_band + flare(thq, Vq)
    stand = 0.0008 + dist * np.sin(np.radians(point_fold_deg))                                # not pressed flat: a soft roll
    need = under(thq, Vq) + 0.0015 + point_thick / 2 - base_r                                # rest on the tie/jacket, 1.5 mm above
    need = np.maximum.accumulate(np.maximum(need, 0), axis=1)                                 # once lifted, it stays lifted
    lift_ = need.copy()
    for _ in range(8):                                                                        # a starched leaf bends smoothly
        lift_ = np.maximum(need, _smooth1d(_smooth1d(lift_, 3.0, 0), 1.5, 1))
    lift_ = np.maximum(_smooth1d(lift_, 1.0, 0), need)
    rq = base_r + np.maximum(stand, lift_)
    fold = ww < 0
    rq[:, fold] = on_band[:, fold] - point_thick / 2 - 0.0003 + thick / 2                     # the fold wraps over the stand's top
    Vq[:, fold] = Fv[:, None] + thick / 2 + point_thick / 2 + 0.0003
    Pq = np.stack([rq * np.sin(thq), rq * np.cos(thq), Vq], 2)
    # the full leaf: right front ... nape ... left front (mirrored halves meet at the nape)
    Pr = Pq * np.array([-1, 1, 1])
    Pfull = np.concatenate([Pr, Pq[::-1][1:]], 0)
    thf = np.concatenate([-thq, thq[::-1][1:]], 0)
    outq = np.stack([np.sin(thf), np.cos(thf), np.zeros_like(thf)], 2)
    Vp, Fp, UVp_ = thick_sheet(Pfull, _grid_normals(Pfull, outq), point_thick)

    Vs, Fs, UVs, off = [Vband, Vp], [Fband, Fp + len(Vband)], [UVband, UVp_ + np.array([0.0, 0.25])], 0
    V = np.vstack(Vs); F = np.vstack(Fs); UV = np.vstack(UVs)
    rr0 = float(Rin(np.array([0.0]))[0])
    info = dict(inner_radius_front_mm=round(1000 * rr0, 1), circumference_cm=round(100 * circ, 1), lift_mm=round(1000 * lift, 1),
                base_z_mm=round(1000 * base_z, 1), tilt_mm=round(1000 * tilt, 1), top_front_mm=round(1000 * top_front, 1),
                top_back_mm=round(1000 * top_back, 1), fall_lift_max_mm=round(1000 * float((rq - base_r).max()), 1))
    return V, F, dict(info, R=Rin, th0=th0, bottom=bottom, height=height, UV=UV)


def skin_outside(Lq_posed, R, bottom, height, th0, below=0.004):
    """Neck skin points that come out through the collar: inside the band's height and further out than its inner wall (local
    frame of the collar). Ignores the front opening (the tie knot covers it)."""
    th = np.arctan2(Lq_posed[:, 0], Lq_posed[:, 1]); ath = np.abs(th)
    z = Lq_posed[:, 2]; rad = np.hypot(Lq_posed[:, 0], Lq_posed[:, 1])
    inband = (z > bottom(ath) + below) & (z < bottom(ath) + height(ath) - 0.002) & (ath > th0 + 0.05)
    return inband & (rad > R(ath) - 0.0005)


def write_obj(path, V_cm, F, name="WingCollar", crease_deg=50.0):
    """Static mesh for Unreal (centimetres, Unreal axes). Normals are smooth across each surface and sharp at the 3 mm rims (crease),
    written per corner; simple planar UVs so Unreal can build lightmaps."""
    V = np.asarray(V_cm, float); F = np.asarray(F)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); area = np.linalg.norm(fn, axis=1, keepdims=True)
    fu = fn / np.maximum(area, 1e-12)
    vf = [[] for _ in range(len(V))]
    for fi, tri in enumerate(F):
        for v in tri:
            vf[v].append(fi)
    cosl = np.cos(np.radians(crease_deg)); normals = []; nidx = np.zeros(F.shape, int)
    for fi, tri in enumerate(F):
        for k, v in enumerate(tri):
            adj = [g for g in vf[v] if fu[g] @ fu[fi] > cosl]
            n = (fn[adj]).sum(0); n /= np.linalg.norm(n) + 1e-12
            nidx[fi, k] = len(normals); normals.append(n)
    uv = (V[:, [0, 2]] - V[:, [0, 2]].min(0)) / max(1e-6, float(np.ptp(V[:, [0, 2]])))
    with open(path, "w", encoding="ascii") as f:
        nl = chr(10)
        f.write("o %s" % name + nl)
        for v in V:
            f.write("v %.5f %.5f %.5f" % tuple(v) + nl)
        for t in uv:
            f.write("vt %.5f %.5f" % tuple(t) + nl)
        for n in normals:
            f.write("vn %.5f %.5f %.5f" % tuple(n) + nl)
        for fi, tri in enumerate(F):
            f.write("f " + " ".join("%d/%d/%d" % (tri[k] + 1, tri[k] + 1, nidx[fi, k] + 1) for k in range(3)) + nl)
