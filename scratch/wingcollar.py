# wingcollar.py <body.fbx> <face.fbx> <outfit.fbx> <out_dir>   (16 Nov, user: wing collar like his drawing; the home-PC attempt was ugly)
# A 1910s wing collar built per person from the neck itself (fit space: metres, Z up, front = -Y):
#   - starched band, NOT following the neck contour: a smooth oval (ellipse) sized from the neck's cross-sections, found by slicing
#     the face mesh along the neck_01 -> neck_02 axis (exact plane/mesh cuts, first hit from the axis per angle)
#   - top ring = neck at Adam's-apple height + ~1.5 cm round; the bottom ring only as much bigger as the neck base needs (curved band)
#   - bottom and top edges are straight planar cuts (back higher than the front), band 5-6 cm high
#   - open at the front for the tie knot; the two top front corners folded out and down into wings over a crisp rounded fold
#   - one welded sheet with thickness, rounded edges
# Pose check: face skinned with its own weights, head turned / nodded at neck_02 + head; the collar rides rigidly on neck_01.
# Writes <out_dir>/collar.npz (V, F, UV, part), scene.npz (face neutral + posed, body, outfit for previews), params.json, report.json
# Parameters via env WC_P='{"KEY": value}'.
import sys, os, json, numpy as np
sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body
from garmentfit.core import qa

P = dict(BOT_F=0.008, BOT_B=0.035, H_F=0.048, H_B=0.057, NECK_PLUS=0.015, MIN_CLEAR=0.0025, GAP_BOT=0.004, GAP_TOP=0.010,
         WING_A=0.016, WING_B=0.027, FOLD=176.0, BEND_R=0.0016, TIP_ROUND=0.003, THICK=0.0022, NT=200, NV=16, NW=22, NWD=14,
         TURN=35.0, NOD=20.0, TOP_MARGIN=0.003, MAX_FLARE=0.012, MIN_AB=0.8, W_BOT=0.3, HID=0.008, FIT_S=0.35, FLARE=0.003, DCY0=0.0)
P.update(json.loads(os.environ.get("WC_P", "{}")))


def frame(body):
    bix = {n: i for i, n in enumerate(body.bones)}
    n1 = body.rest[bix["neck_01"]][:3, 3].copy(); n2 = body.rest[bix["neck_02"]][:3, 3]
    ax = n2 - n1; ax /= np.linalg.norm(ax)
    xh = np.array([1.0, 0, 0]); xh -= ax * (xh @ ax); xh /= np.linalg.norm(xh)
    yh = np.cross(ax, xh)                       # points to the BACK (+Y side); front = -yh
    assert yh[1] > 0
    return bix, n1, ax, xh, yh


def to_loc(V, fr):
    n1, ax, xh, yh = fr; r = V - n1
    return np.stack([r @ xh, r @ yh, r @ ax], 1)


def from_loc(L, fr):
    n1, ax, xh, yh = fr
    return n1 + np.outer(L[:, 0], xh) + np.outer(L[:, 1], yh) + np.outer(L[:, 2], ax)


def neck_profile(V, F, fr, hs, nang=120):
    """first-hit radius of the skin from the neck axis, per angle, per height (exact plane cuts of the mesh)."""
    L = to_loc(V, fr); ang = np.linspace(-np.pi, np.pi, nang, endpoint=False); dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
    R = np.full((len(hs), nang), np.nan)
    for j, z in enumerate(hs):
        hf = L[F, 2] - z; s = np.sign(hf); cr = (s.min(1) < 0) & (s.max(1) > 0)
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            m = cr & (np.sign(hf[:, a]) != np.sign(hf[:, b]))
            t = hf[:, a] / (hf[:, a] - hf[:, b] + 1e-30)
            p = np.full((len(F), 2), np.nan); p[m] = (L[F[m, a], :2] + t[m, None] * (L[F[m, b], :2] - L[F[m, a], :2]))
            pts.append(p)
        P0 = np.stack(pts, 1)                    # (m,3,2) up to 2 valid per crossing triangle
        segs = []
        for f in np.nonzero(cr)[0]:
            q = P0[f][~np.isnan(P0[f, :, 0])]
            if len(q) == 2: segs.append(q)
        if not segs: continue
        S = np.array(segs); A_ = S[:, 0]; D_ = S[:, 1] - S[:, 0]
        # ray r*dir = A + u*D  -> solve per ray/segment
        den = dirs[:, 0, None] * D_[None, :, 1] - dirs[:, 1, None] * D_[None, :, 0]
        u = (dirs[:, 0, None] * A_[None, :, 1] - dirs[:, 1, None] * A_[None, :, 0]) / (-den + 1e-30) * -1
        # r from cross(A + uD, dir) = 0 ; r = (A+uD).dir
        u = (A_[None, :, 0] * dirs[:, 1, None] - A_[None, :, 1] * dirs[:, 0, None]) / (D_[None, :, 1] * dirs[:, 0, None] - D_[None, :, 0] * dirs[:, 1, None] + 1e-30)
        X = A_[None, :, 0] + u * D_[None, :, 0]; Y = A_[None, :, 1] + u * D_[None, :, 1]
        r = X * dirs[:, 0, None] + Y * dirs[:, 1, None]
        ok = (u >= 0) & (u <= 1) & (r > 0.02) & (r < 0.14)
        r = np.where(ok, r, np.inf); rmin = r.min(1); rmin[np.isinf(rmin)] = np.nan; R[j] = rmin
    return ang, R


def ell_circ(A, B):
    return np.pi * (3 * (A + B) - np.sqrt((3 * A + B) * (A + 3 * B)))


def main():
    bodyf, facef, outf, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
    body = load_body(bodyf); fa = load_body(facef); go = load_body(outf)
    bix, n1, ax, xh, yh = frame(body); fr = (n1, ax, xh, yh)
    rep = dict()
    gdel, oinfo, top_out, r_out = old_collar(go, outf, fr, out)
    rep["old_collar"] = oinfo

    # ---------------- neck measurement
    hs = np.arange(-0.02, 0.121, 0.002)
    ang, R = neck_profile(fa.verts, fa.faces, fr, hs)
    def circ_at(j):
        r = R[j]; ok = ~np.isnan(r)
        if ok.sum() < len(r) * 0.8: return np.nan
        rr = np.interp(ang, ang[ok], r[ok], period=2 * np.pi); x, y = rr * np.cos(ang), rr * np.sin(ang)
        return float(np.sum(np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]]))))
    circs = np.array([circ_at(j) for j in range(len(hs))])
    # Adam's apple height: the face vertex whose main bone is FACIAL_C_AdamsApple (fallback: narrowest neck between 4 and 7 cm)
    aa = [i for i, n in enumerate(fa.bones) if n == "FACIAL_C_AdamsApple"]
    if aa and (fa.w_idx[:, 0] == aa[0]).any():
        h_aa = float(np.median(to_loc(fa.verts[fa.w_idx[:, 0] == aa[0]], fr)[:, 2]))
    else:
        jj = np.nanargmin(np.where((hs > 0.04) & (hs < 0.07), circs, np.nan)); h_aa = float(hs[jj])
    j_aa = int(np.argmin(np.abs(hs - h_aa))); neck_circ = float(np.nanmean(circs[max(0, j_aa - 2): j_aa + 3]))
    print("neck circumference by height above neck_01 (cm):", " ".join("%.0f:%.1f" % (h * 100, c * 100) for h, c in zip(hs[::5], circs[::5])))
    print("Adam's apple at %.1f cm above neck_01, neck there %.1f cm round" % (h_aa * 100, neck_circ * 100))

    # ---------------- band edges (planar cuts): z along the neck axis, s = (1 + sin t)/2 = 0 at the front, 1 at the back
    def bot(t): return P["BOT_F"] + (P["BOT_B"] - P["BOT_F"]) * (1 + np.sin(t)) / 2
    def hgt(t): return P["H_F"] + (P["H_B"] - P["H_F"]) * (1 + np.sin(t)) / 2
    def top(t): return bot(t) + hgt(t)

    # ---------------- skin points in the band (each angle, each height between the bottom and the top edge, plus a margin above)
    sel = (hs > h_aa - 0.012) & (hs < h_aa + 0.012)
    Rm = np.nanmax(R[sel], 0); x = Rm * np.cos(ang); y = Rm * np.sin(ang)
    cx1 = (np.nanmax(x) + np.nanmin(x)) / 2; cy_aa = (np.nanmax(y) + np.nanmin(y)) / 2
    target = neck_circ + P["NECK_PLUS"]
    TT, HH = np.meshgrid(ang, hs); ok = ~np.isnan(R)
    PX = (R * np.cos(TT))[ok]; PY = (R * np.sin(TT))[ok]; PZ = HH[ok]; PT = TT[ok]
    # only the upper part of the band sizes the collar; lower down the neck flares into the shoulders, the collar's lower part goes
    # into the skin there and a shirt piece (the skirt) covers the shoulders out to the jacket
    inband = (PZ >= bot(PT) + P["FIT_S"] * hgt(PT)) & (PZ <= top(PT) + P["TOP_MARGIN"])
    PX, PY, PZ, PT = PX[inband], PY[inband], PZ[inband], PT[inband]
    S = np.clip((PZ - bot(PT)) / hgt(PT), 0, 1)
    c = P["MIN_CLEAR"]
    # ---------------- inner surface = two smooth ellipses (bottom ring s=0, top ring s=1), straight lines between them: a curved band,
    # FLARE wider at the bottom. Smallest top ring that keeps every skin point of the upper band inside with the clearance, at least
    # neck + NECK_PLUS round.
    from scipy.optimize import minimize
    FL = P["FLARE"]
    def q_of(v):
        A1_, B1_, cy1_ = v; A0_, B0_, cy0_ = A1_ + FL, B1_ + FL, cy1_ + P["DCY0"]
        A = A1_ + (1 - S) * (A0_ - A1_); B = B1_ + (1 - S) * (B0_ - B1_); cy = cy1_ + (1 - S) * (cy0_ - cy1_)
        return ((PX - cx1) / (A - c)) ** 2 + ((PY - cy) / (B - c)) ** 2
    cons = [dict(type="ineq", fun=lambda v: 1 - q_of(v)),
            dict(type="ineq", fun=lambda v: ell_circ(v[0], v[1]) - target),
            dict(type="ineq", fun=lambda v: np.array([v[1] - v[0] * P["MIN_AB"], v[0] - v[1] * P["MIN_AB"]]))]
    res = minimize(lambda v: ell_circ(v[0], v[1]), np.array([0.07, 0.07, cy_aa]), constraints=cons, method="SLSQP", options=dict(maxiter=500, ftol=1e-12))
    A1, B1, cy1 = res.x
    qmax = q_of(res.x).max()
    print("ring fit: %s, worst skin point %.3f (<= 1 is inside)" % (res.message, qmax))
    if qmax > 1.001:
        g = 0.0
        while q_of(np.array([A1 + g, B1 + g, cy1])).max() > 1 and g < 0.03: g += 0.0002
        A1 += g; B1 += g; print("grown %.1f mm to clear every point" % (g * 1000))
    A0, B0, cy0, cx0 = A1 + FL, B1 + FL, cy1 + P["DCY0"], cx1
    dcy = cy0 - cy1
    qq = q_of(np.array([A1, B1, cy1]))
    bind_ = np.argsort(-qq)[:40]
    print("binding skin points (angle from front deg, h cm, r cm, s):", sorted(set((int(round(np.degrees(PT[i]) + 90)) // 10 * 10, round(PZ[i] * 100, 1), round(np.hypot(PX[i], PY[i]) * 100, 1), round(S[i], 2)) for i in bind_))[:40])
    print("top ring %.1f x %.1f cm (%.1f round, target %.1f), bottom ring %.1f x %.1f cm (%.1f round), centre y top %.1f mm, bottom %.1f mm"
          % (2 * A1 * 100, 2 * B1 * 100, ell_circ(A1, B1) * 100, target * 100, 2 * A0 * 100, 2 * B0 * 100, ell_circ(A0, B0) * 100, cy1 * 1000, cy0 * 1000))

    def ring(s):
        return (A1 + (1 - s) * (A0 - A1), B1 + (1 - s) * (B0 - B1), cx1 + (1 - s) * (cx0 - cx1), cy1 + (1 - s) * (cy0 - cy1))

    # ---------------- mid-surface of the band: grid (t, w) ; the front edges at t_L(w), t_R(w); the top near the front lowered to the fold line
    T2 = P["THICK"] / 2
    def mid_pt(t, s):
        A, B, cx, cy = ring(s); A = A + T2; B = B + T2                # mid-surface = inner surface + half thickness
        z = bot(t) + s * hgt(t)
        return np.stack([cx + A * np.cos(t), cy + B * np.sin(t), z], -1)
    def half_gap_t(s):
        g = (P["GAP_BOT"] + (P["GAP_TOP"] - P["GAP_BOT"]) * s) / 2; A, B, _, _ = ring(s)
        return g / (A + T2)
    # arc length from the front edge along the top ring, to place the fold line
    def arc_from_edge(t_edge, t, s):
        tt = np.linspace(t_edge, t, 60); p = mid_pt(tt, np.full_like(tt, s))
        return np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))
    NT, NV = int(P["NT"]), int(P["NV"])
    # column parameter: denser near the front ends
    t_front = -np.pi / 2
    # columns as arc positions: map u -> t from left edge to right edge (left = smaller t)
    WA, WB = P["WING_A"], P["WING_B"]
    def col_t(u, s):
        g = half_gap_t(s); tL = t_front + g; tR = t_front + 2 * np.pi - g
        # warp u so that ~22 columns cover each wing zone
        return tL + u * (tR - tL)
    # find the fold zone in u: arc WB from each edge at the top
    s_top = 1.0
    tL_top = col_t(0.0, s_top); total_arc = arc_from_edge(tL_top, col_t(1.0, s_top), s_top)
    uw = WB / total_arc                           # u extent of each wing zone
    NWc = int(P["NW"])
    u_cols = np.unique(np.r_[np.linspace(0, uw, NWc), np.linspace(uw, 1 - uw, NT - 2 * NWc + 2), np.linspace(1 - uw, 1, NWc)])
    NTc = len(u_cols)
    # top fraction per column: inside the wing zone the band's top is the fold line (from WING_A below the top at the edge up to the top at WB)
    def top_frac(u, t):
        d = np.minimum(u, 1 - u) / uw                # 0 at the front edge, 1 at the end of the wing zone
        drop = WA * np.clip(1 - d, 0, 1)
        return 1 - drop / hgt(t)
    Vm = np.zeros((NV, NTc, 3)); UVb = np.zeros((NV, NTc, 2))
    for i, u in enumerate(u_cols):
        t_top = col_t(u, 1.0); tf = top_frac(u, t_top)
        for j in range(NV):
            s = tf * j / (NV - 1)
            t = col_t(u, s)
            Vm[j, i] = mid_pt(np.array(t), np.array(s))
            UVb[j, i] = (u * total_arc, s * hgt(t))
    # ---------------- assemble the sheet: band grid + 2 wing grids glued along the fold line
    verts = [Vm.reshape(-1, 3)]; uvs = [UVb.reshape(-1, 2)]; part = [np.zeros(NV * NTc, int)]
    vid = lambda j, i: j * NTc + i
    tris = []
    for j in range(NV - 1):
        for i in range(NTc - 1):
            a, b, c_, d = vid(j, i), vid(j, i + 1), vid(j + 1, i + 1), vid(j + 1, i)
            tris += [(a, b, c_), (a, c_, d)]
    nb = NV * NTc
    # band normals (outward, away from the neck axis)
    def band_frame(i, side):
        j = NV - 1; p = Vm[j, i]
        du = Vm[j, min(i + 1, NTc - 1)] - Vm[j, max(i - 1, 0)]; dv = Vm[j, i] - Vm[j - 1, i]
        n = np.cross(du, dv); n /= np.linalg.norm(n)
        if n[:2] @ (p[:2] - np.array([cx1, cy1])) < 0: n = -n
        return p, du / np.linalg.norm(du), dv / np.linalg.norm(dv), n
    wing_info = []
    for side in (0, 1):
        cols = np.nonzero(u_cols <= uw + 1e-9)[0] if side == 0 else np.nonzero(u_cols >= 1 - uw - 1e-9)[0][::-1]
        # cols ordered from the front edge (Pa) to the end of the wing zone (Pb)
        Q = Vm[NV - 1, cols]                        # fold line points (mid-surface)
        # fold coordinates: tau along the fold (arc length), corner apex C in developed coords
        seg = np.linalg.norm(np.diff(Q, axis=0), axis=1); tau = np.r_[0, np.cumsum(seg)]; Lf = tau[-1]
        a, b = WA, WB                                # developed triangle Pa=(0,H-a), Pb=(b,H), C=(0,H)
        Ld = np.hypot(a, b); tau_n = tau / Lf * Ld  # developed fold coordinate
        f1, f2 = tau_n * b / a, a * (Ld - tau_n) / b
        kk = max(P["TIP_ROUND"], 1e-5)                 # soft minimum = slightly rounded wing tip
        dmax = -kk * np.logaddexp(-f1 / kk, -f2 / kk); dmax = np.clip(dmax, 0, np.minimum(f1, f2))
        dmax = np.maximum(dmax, 1e-6)
        Rb = P["BEND_R"]; alpha = np.radians(P["FOLD"]); Lb = alpha * Rb
        NWD = int(P["NWD"])
        k0 = sum(len(v) for v in verts)
        Wv = np.zeros((NWD, len(cols), 3)); Wuv = np.zeros((NWD, len(cols), 2))
        for ci, col in enumerate(cols):
            p, eu, ev, en = band_frame(col, side)
            # in-surface direction perpendicular to the fold, toward the corner (developed n_f = (-a, b)/L in (u-from-edge, v))
            eu_out = eu if side == 1 else -eu        # direction along the band away from the front edge... for side 0 cols go +u (away from edge)
            eu_away = eu if side == 0 else -eu       # +u for the left wing moves away from the front edge
            ep = (-a * eu_away + b * ev) / Ld; ep -= en * (ep @ en); ep /= np.linalg.norm(ep)
            for dj in range(NWD):
                dd = dmax[ci] * (dj / (NWD - 1)) ** 1.5      # rows denser in the bend
                if dd <= Lb:
                    beta = dd / Rb; Cc = p + Rb * en
                    q = Cc + Rb * (-np.cos(beta) * en + np.sin(beta) * ep)
                else:
                    beta = alpha; Cc = p + Rb * en
                    q0 = Cc + Rb * (-np.cos(alpha) * en + np.sin(alpha) * ep)
                    q = q0 + (dd - Lb) * (np.sin(alpha) * en + np.cos(alpha) * ep)
                Wv[dj, ci] = q
                # developed coords of the unfolded corner point for UVs
                fu = tau_n[ci] * b / Ld - dd * a / Ld; fv_ = UVb[NV - 1, cols[0]][1] + tau_n[ci] * a / Ld + dd * b / Ld
                u0 = UVb[NV - 1, cols[0]][0]
                Wuv[dj, ci] = (u0 + (fu if side == 0 else -fu), fv_)
        # glue row 0 to the band's fold vertices
        idx = np.zeros((NWD, len(cols)), int)
        idx[0] = [vid(NV - 1, col) for col in cols]
        newv = Wv[1:].reshape(-1, 3); idx[1:] = (np.arange(len(newv)) + k0).reshape(NWD - 1, len(cols))
        idx[:, 0] = idx[0, 0]; idx[:, -1] = idx[0, -1]          # the wing's ends close onto the fold's end points
        verts.append(newv); uvs.append(Wuv[1:].reshape(-1, 2)); part.append(np.ones(len(newv), int))
        for dj in range(NWD - 1):
            for ci in range(len(cols) - 1):
                a_, b_, c_, d_ = idx[dj, ci], idx[dj, ci + 1], idx[dj + 1, ci + 1], idx[dj + 1, ci]
                tri = [(a_, b_, c_), (a_, c_, d_)] if side == 0 else [(a_, c_, b_), (a_, d_, c_)]
                tris += tri
        wing_info.append(dict(tip=Wv[-1, int(np.argmax(dmax))].tolist(), fold_len_cm=round(Lf * 100, 2)))
    Vmid = np.vstack(verts); UVm = np.vstack(uvs); partm = np.concatenate(part); Fm = np.array(tris)
    # drop degenerate triangles and merge coincident vertices (wing apex rows of zero width)
    key = np.round(Vmid / 1e-6).astype(np.int64); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
    Vmid = Vmid[first]; UVm = UVm[first]; partm = partm[first]; Fm = inv[Fm]
    Fm = Fm[(Fm[:, 0] != Fm[:, 1]) & (Fm[:, 1] != Fm[:, 2]) & (Fm[:, 0] != Fm[:, 2])]
    # orient: normals of the band outward
    fn = np.cross(Vmid[Fm[:, 1]] - Vmid[Fm[:, 0]], Vmid[Fm[:, 2]] - Vmid[Fm[:, 0]])
    fc = Vmid[Fm].mean(1); bandf = partm[Fm].max(1) == 0
    outward = np.sum(fn[bandf, :2] * (fc[bandf, :2] - np.array([cx1, cy1])), 1)
    if np.mean(outward > 0) < 0.5: Fm = Fm[:, ::-1]
    V, F, UV, part = thicken(Vmid, Fm, UVm, partm, T2)
    CV = from_loc(V, fr)

    # ---------------- pose checks
    WI, WV = remap(fa, body)
    def pose(name):
        tw, nd = np.radians(P["TURN"]), np.radians(P["NOD"])
        if name == "neutral": return {}
        if name.startswith("turn"):
            sg = 1 if name.endswith("left") else -1
            return {"neck_02": ax * sg * tw * 0.4, "head": ax * sg * tw * 0.6}
        if name == "nod": return {"neck_02": xh * nd * 0.4, "head": xh * nd * 0.6}
        if name == "lookup": return {"neck_02": -xh * nd * 0.3, "head": -xh * nd * 0.4}
    def fk_rad(rv):
        return qa.fk(body, {k: np.degrees(v) for k, v in rv.items()})
    # dense skin samples on face triangles near the neck
    Lf_ = to_loc(fa.verts, fr); nearf = (np.hypot(Lf_[:, 0], Lf_[:, 1]) < 0.13)[fa.faces].all(1) & (Lf_[fa.faces, 2].max(1) > -0.01) & (Lf_[fa.faces, 2].min(1) < 0.14)
    Fn = fa.faces[nearf]; bw = []
    for i in range(7):
        for j in range(7 - i):
            bw.append((i / 6, j / 6, 1 - i / 6 - j / 6))
    bw = np.array(bw)
    collar_in = to_loc(CV, fr)
    from scipy.spatial import cKDTree
    ctree = cKDTree(CV)
    poses = {}
    posed_face = {}
    for pn in ("neutral", "turn_left", "turn_right", "nod", "lookup"):
        Dm = fk_rad(pose(pn))
        FVp = qa.skin(Dm, fa.verts, WI, WV); posed_face[pn] = FVp
        S_ = np.einsum("kc,fcx->fkx", bw, FVp[Fn]).reshape(-1, 3)
        L = to_loc(S_, fr)
        # poke through the band: point between bottom and top edge at its angle and outside the inner surface
        # find the band param (t, s) of the point: use the ring at the point's height fraction (iterate twice)
        th = np.arctan2(L[:, 1] - cy1, L[:, 0] - cx1)
        s = np.clip((L[:, 2] - bot(th)) / hgt(th), -1, 2)
        Ar, Br, cxr, cyr = ring(np.clip(s, 0, 1))
        th = np.arctan2((L[:, 1] - cyr) / Br, (L[:, 0] - cxr) / Ar)
        s = (L[:, 2] - bot(th)) / hgt(th)
        Ar, Br, cxr, cyr = ring(np.clip(s, 0, 1))
        q = ((L[:, 0] - cxr) / Ar) ** 2 + ((L[:, 1] - cyr) / Br) ** 2
        # is the angle inside the band (not in the front gap)?
        g = half_gap_t(np.clip(s, 0, 1)); dfront = np.abs(((th - t_front + np.pi) % (2 * np.pi)) - np.pi)
        inb = (s >= 0) & (s <= 1) & (dfront > g)
        through = inb & (q > 1)
        rad = np.hypot(L[:, 0] - cxr, L[:, 1] - cyr); r_in = Ar * Br / np.sqrt((Br * np.cos(th)) ** 2 + (Ar * np.sin(th)) ** 2)
        clear = (np.sqrt(np.clip(1 / np.maximum(q, 1e-9), 0, None)) - 1) * rad
        # closest skin to any collar surface point (chin on the wings etc.)
        dd, _ = ctree.query(S_)
        above = ~inb
        poses[pn] = dict(skin_through_band=int(through.sum()), worst_mm=round(float(((rad - r_in)[through]).max() * 1000), 1) if through.any() else 0.0,
                         min_clear_in_band_mm=round(float(clear[inb & ~through].min() * 1000), 1) if (inb & ~through).any() else None,
                         min_dist_skin_to_collar_mm=round(float(dd.min() * 1000), 1),
                         skin_within_2mm_of_collar=int((dd < 0.002).sum()))
        print("%-10s %s" % (pn, poses[pn]))
    rep["poses"] = poses

    # ---------------- save
    np.savez(out + "/collar.npz", V=CV, F=F, UV=UV, part=part)
    bh_path = os.path.join(os.path.dirname(outf), os.path.splitext(os.path.basename(outf))[0] + "_body_hidden.fbx")
    bh = load_body(bh_path) if os.path.exists(bh_path) else body
    texp = os.path.join(os.path.dirname(outf), "textures", os.path.splitext(os.path.basename(outf))[0] + "_D.png")
    np.savez(out + "/scene.npz", FV=fa.verts, FT=fa.faces, BV=bh.verts, BT=bh.faces, GV=go.verts, GT=go.faces, GUV=go.uv, GDEL=gdel, TEX=os.path.abspath(texp),
             base=n1 + ax * P["BOT_B"], ax=ax, n1=n1, xh=xh, yh=yh,
             **{"FV_" + k: v for k, v in posed_face.items()})
    meas = dict(neck_circ_cm=round(neck_circ * 100, 1), adams_apple_h_cm=round(h_aa * 100, 1),
                top_ring_cm=[round(2 * A1 * 100, 2), round(2 * B1 * 100, 2)], top_inner_circ_cm=round(ell_circ(A1, B1) * 100, 1),
                bottom_ring_cm=[round(2 * A0 * 100, 2), round(2 * B0 * 100, 2)], bottom_inner_circ_cm=round(ell_circ(A0, B0) * 100, 1),
                centre_cm=[round(cx1 * 100, 2), round(cy1 * 100, 2)], bottom_centre_shift_mm=round(dcy * 1000, 1),
                height_front_cm=P["H_F"] * 100, height_back_cm=P["H_B"] * 100, wings=wing_info,
                verts=len(CV), tris=len(F))
    rep["measure"] = meas
    json.dump(P, open(out + "/params.json", "w"), indent=1)
    json.dump(rep, open(out + "/report.json", "w"), indent=1)
    print(json.dumps(meas))


def face_colours(go, outf):
    import cv2
    texp = os.path.join(os.path.dirname(outf), "textures", os.path.splitext(os.path.basename(outf))[0] + "_D.png")
    tex = cv2.imread(texp)[:, :, ::-1]; Ht, Wt = tex.shape[:2]
    cols = []
    for w in ((1/3, 1/3, 1/3), (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6)):
        u = np.einsum("k,fkx->fx", np.array(w), go.uv)
        cols.append(tex[np.clip(((1 - u[:, 1] % 1) * Ht).astype(int), 0, Ht - 1), np.clip(((u[:, 0] % 1) * Wt).astype(int), 0, Wt - 1)].astype(float))
    return np.median(np.stack(cols), 0)


def old_collar(go, outf, fr, out):
    """faces of the outfit's own white shirt collar (to delete under the new collar)."""
    col = face_colours(go, outf); lum = col.mean(1)
    L = to_loc(go.verts[go.faces].mean(1), fr); r = np.hypot(L[:, 0], L[:, 1]); h = L[:, 2]
    th = np.degrees(np.arctan2(L[:, 1], L[:, 0]))
    white = lum > 150
    sel = white & (r < 0.12) & (h > 0.0)
    np.save(out + "/outfit_white.npy", white)
    # top edge of what stays (jacket collar, tie band, knot) by angle around the neck axis, and its radius there
    keepv = np.unique(go.faces[~sel]); LV = to_loc(go.verts[keepv], fr); rv = np.hypot(LV[:, 0], LV[:, 1]); tv = np.arctan2(LV[:, 1], LV[:, 0])
    m = (rv > 0.060) & (rv < 0.11) & (LV[:, 2] > -0.06)
    nb = 72; edges = np.linspace(-np.pi, np.pi, nb + 1); mids = (edges[1:] + edges[:-1]) / 2
    tops = np.full(nb, np.nan); rads = np.full(nb, np.nan)
    for k in range(nb):
        mk = m & (tv >= edges[k]) & (tv < edges[k + 1])
        if mk.any():
            tops[k] = LV[mk, 2].max(); mm = mk & (LV[:, 2] > tops[k] - 0.006); rads[k] = rv[mm].min()
    g = ~np.isnan(tops)
    tops = np.interp(mids, mids[g], tops[g], period=2 * np.pi); rads = np.interp(mids, mids[g], rads[g], period=2 * np.pi)
    top_out = lambda t: np.interp(t, mids, tops, period=2 * np.pi)
    r_out = lambda t: np.interp(t, mids, rads, period=2 * np.pi)
    print("outfit top edge after the cut (from the front, every 30 deg): h", [round(100 * top_out(np.radians(a - 90)), 1) for a in range(0, 360, 10)],
          "r", [round(100 * r_out(np.radians(a - 90)), 1) for a in range(0, 360, 10)])
    return np.nonzero(sel)[0], dict(white_faces_near_neck=int(sel.sum())), top_out, r_out


def thicken(Vm, Fm, UVm, partm, T2, nrim=6):
    """sheet with thickness: outer = mid + n*T2, inner = mid - n*T2, boundary closed with a rounded rim."""
    n = np.zeros_like(Vm); fn = np.cross(Vm[Fm[:, 1]] - Vm[Fm[:, 0]], Vm[Fm[:, 2]] - Vm[Fm[:, 0]])
    for k in range(3): np.add.at(n, Fm[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    nv = len(Vm)
    Vo = Vm + n * T2; Vi = Vm - n * T2
    V = [Vo, Vi]; F = [Fm, Fm[:, ::-1] + nv]; UV = [UVm, UVm]; part = [partm, partm]
    # boundary edges (used once), oriented as in their triangle
    E = np.vstack([Fm[:, [0, 1]], Fm[:, [1, 2]], Fm[:, [2, 0]]])
    key = np.sort(E, 1); u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bE = E[cnt[inv.ravel()] == 1]
    # in-surface outward direction at boundary vertices
    bv = np.unique(bE)
    tan = np.zeros_like(Vm)
    for a, b in bE:
        d = Vm[b] - Vm[a]; tan[a] += d; tan[b] += d
    out = np.cross(tan, n); out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
    # sign: away from the sheet (check against the triangle centroid of the edge)
    tri_of = {}
    for fi, f in enumerate(Fm):
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])): tri_of[(a, b)] = fi
    sgn = np.zeros(len(Vm))
    for a, b in bE:
        c = Vm[Fm[tri_of[(a, b)]]].mean(0)
        for v in (a, b): sgn[v] += np.sign((Vm[v] - c) @ out[v])
    out *= np.where(sgn >= 0, 1, -1)[:, None]
    # rim rings: phi from 0 (outer) to pi (inner)
    phis = np.linspace(0, np.pi, nrim + 1)[1:-1]
    base = 2 * nv; rim_idx = {}
    Rv = []
    for k, ph in enumerate(phis):
        Rv.append(Vm[bv] + n[bv] * T2 * np.cos(ph) + out[bv] * T2 * np.sin(ph))
    loc = {v: i for i, v in enumerate(bv)}
    Rv = np.vstack(Rv) if len(phis) else np.zeros((0, 3))
    V.append(Rv); UV.append(np.repeat(UVm[bv][None], len(phis), 0).reshape(-1, 2)); part.append(np.repeat(partm[bv][None], len(phis), 0).reshape(-1))
    def ridx(v, k):   # k = 0 outer, 1..nrim-1 rim rings, nrim inner
        if k == 0: return v
        if k == nrim: return v + nv
        return base + (k - 1) * len(bv) + loc[v]
    RF = []
    for a, b in bE:
        for k in range(nrim):
            p0, p1, q0, q1 = ridx(a, k), ridx(b, k), ridx(a, k + 1), ridx(b, k + 1)
            RF += [(b, a, q0)] if False else [(p1, p0, q0), (p1, q0, q1)]
    F.append(np.array(RF))
    return np.vstack(V), np.vstack(F), np.vstack(UV), np.concatenate(part)


def remap(piece, body, fallback="head"):
    bix = {n: i for i, n in enumerate(body.bones)}
    rm = []
    for i, n in enumerate(piece.bones):
        j = i
        while j >= 0 and piece.bones[j] not in bix:
            j = piece.parents[j]
        rm.append(bix[piece.bones[j]] if j >= 0 else bix.get(fallback, 0))
    rm = np.array(rm)
    WI = np.where(piece.w_idx >= 0, rm[np.maximum(piece.w_idx, 0)], -1)
    return WI.astype(np.int32), piece.w_val.astype(np.float32)


if __name__ == "__main__":
    main()
    sys.stdout.flush(); os._exit(0)          # ufbx teardown segfaults on this PC; skip it
