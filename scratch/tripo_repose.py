"""tripo_repose.py <tripo person fbx> <metahuman body fbx> <texture png> <out dir>
12 Nov 2026. A whole Tripo person (UE mannequin bone names, T-pose) -> clothes for a MetaHuman, shape kept:
  - arms lowered onto the MetaHuman's arm line with the person's OWN skin weights (upper arm about the shoulder joint, forearm about
    the elbow), the same thing an animation does: no cloth is pushed or reshaped
  - the Tripo hands are removed (the MetaHuman's own hands show), the head is cut later by the fit (full character)
  - written as OBJ + its texture so the normal keep-shape fit can read it
"""
import sys, os, shutil, numpy as np
sys.path.insert(0, ".")
from scipy.spatial import cKDTree
from garmentfit.io.fbx_read import load_body, load_garment


def rot(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


if __name__ == "__main__":
    src, bodyf, tex, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True); stem = os.path.splitext(os.path.basename(src))[0] + "_posed"
    t = load_body(src); g = load_garment(src); mh = load_body(bodyf)
    # Mixamo skeletons (Olti crowd): canonical UE names so the same arm / hand rules apply
    MIX = {"Hips": "pelvis", "Spine": "spine_01", "Spine1": "spine_02", "Spine2": "spine_03", "Neck": "neck_01", "Head": "head"}
    for sd, s2 in (("Left", "l"), ("Right", "r")):
        MIX.update({sd + "Shoulder": "clavicle_" + s2, sd + "Arm": "upperarm_" + s2, sd + "ForeArm": "lowerarm_" + s2, sd + "Hand": "hand_" + s2,
                    sd + "Hand_end": "hand_end_" + s2, sd + "UpLeg": "thigh_" + s2, sd + "Leg": "calf_" + s2, sd + "Foot": "foot_" + s2, sd + "ToeBase": "ball_" + s2})
    t.bones = [MIX.get(n, n) for n in t.bones]
    ti = {n: i for i, n in enumerate(t.bones)}; mi = {n: i for i, n in enumerate(mh.bones)}
    P = lambda b, n: b.rest[(ti if b is t else mi)[n]][:3, 3]
    # garment vertices take the weights of the nearest skinned vertex (same file, the two readers may order them differently)
    d, j = cKDTree(t.verts).query(g.verts); print("weight transfer: max %.2f mm" % (1000 * d.max()))
    WI, WV = t.w_idx[j], t.w_val[j]; bn = np.array(t.bones)
    def group(pred):
        ids = [i for i, n in enumerate(t.bones) if pred(n)]
        return (np.isin(WI, ids) * WV).sum(1)
    V = g.verts.copy(); Vn = V.copy()
    # the fit will place the clothes neck-to-floor: the MetaHuman joints in this file's frame (same mapping) are where the
    # sleeves must hang. Each arm is turned about its own shoulder and its shoulder joint retargeted onto the MetaHuman's,
    # through the skin weights (a skeleton retarget, like an animation on a different body; no cloth is pushed).
    fl_t, fl_m = t.verts[:, 2].min(), mh.verts[:, 2].min()
    sc = (P(mh, "neck_01")[2] - fl_m) / (P(t, "neck_01")[2] - fl_t)
    to_t = lambda X: np.array([X[0] / sc, X[1] / sc + (P(t, "neck_01")[1] - P(mh, "neck_01")[1] / sc), (X[2] - fl_m) / sc + fl_t])
    print("neck-to-floor scale %.3f" % sc)
    for s in "lr":
        J, E, W = P(t, "upperarm_" + s), P(t, "lowerarm_" + s), P(t, "hand_" + s)
        Jm, Em, Wm = P(mh, "upperarm_" + s), P(mh, "lowerarm_" + s), P(mh, "hand_" + s)
        Jt = to_t(Jm)
        R1 = rot(E - J, Em - Jm); E1 = Jt + R1 @ (E - J)
        R2 = rot(R1 @ (W - E), Wm - Em)
        up = group(lambda n: n.startswith("upperarm") and n.endswith("_" + s))
        lo = group(lambda n: (n.startswith(("lowerarm", "hand")) or any(n.startswith(k) for k in ("index", "middle", "ring", "pinky", "thumb"))) and n.endswith("_" + s))
        print("%s shoulder joint moved %.1f cm" % (s, 100 * np.linalg.norm(Jt - J)))
        A = Jt + (V - J) @ R1.T                                  # upper arm turned about the shoulder, shoulder on the MetaHuman's
        B = E1 + (A - E1) @ R2.T                                 # forearm turned further about the moved elbow
        Vn += up[:, None] * (A - V) + lo[:, None] * (B - V)
        print("%s arm: upper turn %.1f deg, forearm turn %.1f deg" % (s, np.degrees(np.arccos(np.clip((E - J) @ (Em - Jm) / np.linalg.norm(E - J) / np.linalg.norm(Em - Jm), -1, 1))),
              np.degrees(np.arccos(np.clip((R1 @ (W - E)) @ (Wm - Em) / np.linalg.norm(W - E) / np.linalg.norm(Wm - Em), -1, 1)))))
    hand = group(lambda n: n.startswith(("hand", "index", "middle", "ring", "pinky", "thumb")))
    keep = ~(hand[g.faces] > 0.5).any(1)
    # 12 Nov (crowd): anything past the original's wrist (along the forearm) goes too, whatever its weights: leftover finger / palm bits
    # weighted to the forearm floated near the MetaHuman's hands
    hw_ = hand[g.faces].max(1) > 0.1; keep &= ~hw_
    if os.environ.get("CUT_FEET"):   # barefoot originals: their painted feet go, the MetaHuman's own feet show
        foot = group(lambda n: n.startswith(("foot", "ball", "toe")) or "Toe" in n)
        keep &= ~(foot[g.faces].max(1) > 0.3)
    for s_ in "lr":
        E_, Wr_ = P(t, "lowerarm_" + s_), P(t, "hand_" + s_); ax_ = (Wr_ - E_) / np.linalg.norm(Wr_ - E_)
        past = ((g.verts[g.faces].mean(1) - Wr_) @ ax_) > -0.015
        near_arm = np.linalg.norm((g.verts[g.faces].mean(1) - Wr_) - np.outer((g.verts[g.faces].mean(1) - Wr_) @ ax_, ax_), axis=1) < 0.12
        keep &= ~(past & near_arm)   # any corner on the hand: partly-hand wrist triangles stretched into blades in the idle (12 Nov)
    print("hands removed: %d of %d triangles" % ((~keep).sum(), len(keep)))
    # the Tripo person's own painted neck / upper-chest skin (left on the clothes when the fit cuts the head off): removed so the
    # MetaHuman's real skin shows in the open collar. Only near the neck and only where the texture is skin-coloured.
    import cv2
    img = cv2.imdecode(np.fromfile(tex, np.uint8), 1); H_, W_ = img.shape[:2]
    cuv = g.uv.mean(1); px = np.clip((cuv[:, 0] % 1) * (W_ - 1), 0, W_ - 1).astype(int); py = np.clip((1 - cuv[:, 1] % 1) * (H_ - 1), 0, H_ - 1).astype(int)
    hsv = cv2.cvtColor(img[py, px][None].astype(np.uint8), cv2.COLOR_BGR2HSV)[0].astype(float)
    hue, sat, val = hsv[:, 0] * 2, hsv[:, 1] / 255, hsv[:, 2] / 255
    nk = P(t, "neck_01"); cz = g.verts[g.faces].mean(1)
    # skin = close to this person's OWN face colour (sampled on the head), not a general skin range: a tan tweed suit passed
    # the range test and its collar was cut away (VintageBusinessman, 12 Nov)
    lab = cv2.cvtColor(img[py, px][None].astype(np.uint8), cv2.COLOR_BGR2LAB)[0].astype(float)
    face_t = (cz[:, 2] > P(t, "head")[2] + 0.02) & (cz[:, 1] < nk[1] - 0.03)
    ref = np.median(lab[face_t], 0) if face_t.sum() > 20 else None
    if ref is not None:
        skin_col = np.linalg.norm(lab - ref, axis=1) < float(os.environ.get("SKIN_DE", "14"))
        print("face colour (Lab) %s" % ref.round())
    else:
        skin_col = (hue < 35) & (sat > 0.18) & (sat < 0.75) & (val > 0.38)
    near_neck = (cz[:, 2] > P(t, "clavicle_l")[2] - 0.12) & (np.linalg.norm(cz[:, :2] - nk[:2], axis=1) < 0.30)
    skin_tri = skin_col & near_neck
    print("painted neck/chest skin removed: %d triangles" % (skin_tri & keep).sum())
    # only skin pieces that connect up to the head are real neck skin; isolated skin-coloured bits inside the shirt are cloth shading
    # (removing them punched holes that showed the body): put those back
    import scipy.sparse as sp0
    from scipy.sparse.csgraph import connected_components as cc0
    from scipy.spatial import cKDTree as KD0
    gr0 = np.arange(len(g.verts)); pr0 = KD0(g.verts).query_pairs(1e-5, output_type="ndarray")
    for a0, b0 in pr0: gr0[max(a0, b0)] = min(gr0[a0], gr0[b0])
    head_t = (cz[:, 2] > nk[2] + 0.03) & (np.linalg.norm(cz[:, :2] - nk[:2], axis=1) < 0.30)
    seed = skin_tri | head_t; Fs0 = gr0[g.faces][seed]; n0 = len(g.verts)
    A0 = sp0.coo_matrix((np.ones(3 * len(Fs0)), (np.r_[Fs0[:, 0], Fs0[:, 1], Fs0[:, 2]], np.r_[Fs0[:, 1], Fs0[:, 2], Fs0[:, 0]])), shape=(n0, n0))
    _, lb0 = cc0(A0, directed=False); fl0 = np.full(len(g.faces), -1); fl0[seed] = lb0[gr0[g.faces][seed][:, 0]]
    headlabs = np.unique(fl0[head_t]); connected = np.isin(fl0, headlabs)
    restored = skin_tri & ~connected; skin_tri = skin_tri & connected
    print("skin-coloured cloth bits put back (not connected to the neck): %d triangles" % restored.sum())
    # pixel-exact edge (12 Nov): along the neck, a triangle is removed only if it is (almost) all skin; mixed triangles stay and their
    # skin-coloured pixels become see-through (alpha 0) so the cut follows the painted collar line, not the triangle edges
    labimg = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    skinpx = np.linalg.norm(labimg - (ref if ref is not None else labimg.reshape(-1, 3).mean(0)), axis=2) < float(os.environ.get("SKIN_DE", "14"))
    skinpx = cv2.morphologyEx(skinpx.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    alpha = np.full((H_, W_), 255, np.uint8); band = near_neck & (keep | skin_tri); nfull = 0; nmixed = 0
    # only triangles that touch the removed neck skin (or the head) get masked pixels; seams elsewhere on the vest never do
    Fw0 = gr0[g.faces]; touch_v = np.zeros(len(g.verts), bool); touch_v[np.unique(Fw0[skin_tri | head_t])] = True
    touches = touch_v[Fw0].any(1)
    for fi in np.where(band & touches)[0]:
        uvt = g.uv[fi]; pts = np.c_[(uvt[:, 0] % 1) * (W_ - 1), (1 - uvt[:, 1] % 1) * (H_ - 1)].astype(np.int32)
        if np.ptp(uvt[:, 0]) > 0.5 or np.ptp(uvt[:, 1]) > 0.5: continue
        m = np.zeros((H_, W_), np.uint8); cv2.fillConvexPoly(m, pts, 1); x0, y0 = pts.min(0); x1, y1 = pts.max(0) + 1
        mm = m[y0:y1, x0:x1] > 0
        if not mm.any(): continue
        frac = skinpx[y0:y1, x0:x1][mm].mean()
        if skin_tri[fi] and frac < 0.92 and connected[fi]:
            skin_tri[fi] = False; nmixed += 1                       # keep it, mask its skin pixels
        if not skin_tri[fi] and frac > 0.02:
            sub = alpha[y0:y1, x0:x1]; sub[mm & skinpx[y0:y1, x0:x1]] = 0; nfull += 1
    # smooth top edge: the open edge of the kept cloth around the neck, as height per angle; its smooth lower envelope is the new
    # edge, and pixels of edge triangles above it go see-through (the vest top at the back was the zigzag of its own triangles)
    keep2 = keep & ~skin_tri; Fk2 = Fw0[keep2]
    E2 = np.sort(np.concatenate([Fk2[:, [0, 1]], Fk2[:, [1, 2]], Fk2[:, [2, 0]]]), 1); u2, c2 = np.unique(E2, axis=0, return_counts=True)
    bv2 = np.unique(u2[c2 == 1]); Pb = g.verts[bv2]
    inb = (np.linalg.norm(Pb[:, :2] - nk[:2], axis=1) < 0.30) & (Pb[:, 2] > nk[2] - 0.08) & (Pb[:, 2] < nk[2] + 0.06)
    nmask2 = 0
    if inb.sum() > 12 and not os.environ.get("NO_EDGE_LINE"):
        ab = np.arctan2(Pb[inb, 0] - nk[0], Pb[inb, 1] - nk[1]); zb = Pb[inb, 2]
        bins = np.linspace(-np.pi, np.pi, 73); zl = np.full(72, np.nan)
        for k in range(72):
            mk = (ab >= bins[k]) & (ab < bins[k + 1])
            if mk.any(): zl[k] = zb[mk].min()
        ok_ = np.isfinite(zl); xs_ = (bins[:-1] + bins[1:]) / 2
        zl = np.interp(xs_, xs_[ok_], zl[ok_], period=2 * np.pi)
        zr = np.array([zl[[(k + d) % 72 for d in (-2, -1, 0, 1, 2)]].min() for k in range(72)])          # lower envelope
        zs = np.convolve(np.r_[zr[-3:], zr, zr[:3]], np.ones(7) / 7, mode="valid")
        edge_z = lambda a: np.interp(a, xs_, zs, period=2 * np.pi)
        tv = touch_v.copy(); tv[bv2[inb]] = True
        back_t = np.abs(np.arctan2(cz[:, 0] - nk[0], cz[:, 1] - nk[1])) < np.radians(100)       # the back half only (front = open collar)
        cand = keep2 & near_neck & tv[Fw0].any(1) & back_t
        print("edge-line candidates (back half): %d, skipped for UV wrap: %d" % (cand.sum(), (cand & ((np.ptp(g.uv[:, :, 0], 1) > 0.5) | (np.ptp(g.uv[:, :, 1], 1) > 0.5))).sum()))
        print("edge line height above neck joint at the back: %.1f cm, at the sides: %.1f / %.1f cm" % (100 * (edge_z(0.0) - nk[2]), 100 * (edge_z(1.57) - nk[2]), 100 * (edge_z(-1.57) - nk[2])))
        for fi in np.where(cand)[0]:
            uvt = g.uv[fi]
            if np.ptp(uvt[:, 0]) > 0.5 or np.ptp(uvt[:, 1]) > 0.5: continue
            pts = np.c_[(uvt[:, 0] % 1) * (W_ - 1), (1 - uvt[:, 1] % 1) * (H_ - 1)]
            x0, y0 = np.floor(pts.min(0)).astype(int); x1, y1 = np.ceil(pts.max(0)).astype(int) + 1
            yy, xx = np.mgrid[y0:y1, x0:x1]; T = np.c_[pts[1] - pts[0], pts[2] - pts[0]]
            try: Ti = np.linalg.inv(T)
            except np.linalg.LinAlgError: continue
            l12 = (np.stack([xx.ravel() - pts[0, 0], yy.ravel() - pts[0, 1]]).T @ Ti.T); l0 = 1 - l12.sum(1)
            inside = (l0 >= -0.02) & (l12 >= -0.02).all(1)
            if not inside.any(): continue
            V3 = g.verts[g.faces[fi]]; P3 = l0[:, None] * V3[0] + l12[:, :1] * V3[1] + l12[:, 1:] * V3[2]
            above = inside & (P3[:, 2] > edge_z(np.arctan2(P3[:, 0] - nk[0], P3[:, 1] - nk[1])))
            if above.any():
                sub = alpha[y0:y1, x0:x1].reshape(-1); sub[above] = 0; alpha[y0:y1, x0:x1] = sub.reshape(yy.shape); nmask2 += 1
    print("smooth neck edge: %d triangles trimmed to the line" % nmask2)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
    print("pixel-masked edge: %d mixed triangles kept, %d triangles with see-through skin pixels" % (nmixed, nfull))
    keep &= ~skin_tri
    # 12 Nov: the head is cut here (smoothly) instead of by the fit: everything above the collar line goes, and the cut edge (plus the
    # edge left by the painted skin) is moved onto a smooth curve around the neck -> a clean collar instead of a zigzag
    cz_all = g.verts[g.faces].mean(1)
    neck_cut = (cz_all[:, 2] > nk[2] + float(os.environ.get("HEADCUT", "0.08"))) & (np.linalg.norm(cz_all[:, :2] - nk[:2], axis=1) < 0.30)
    keep &= ~neck_cut
    # drop thin slivers along the cut (two rounds): triangles touching the open edge near the neck with a very small angle
    def sliver_round(keep):
        Fk = g.faces[keep]; E_ = np.sort(np.concatenate([Fk[:, [0, 1]], Fk[:, [1, 2]], Fk[:, [2, 0]]]), 1); ue_, ce_ = np.unique(E_, axis=0, return_counts=True)
        bset = np.zeros(len(g.verts), bool); bset[np.unique(ue_[ce_ == 1])] = True
        A_, B_, C_ = Vn[g.faces[:, 0]], Vn[g.faces[:, 1]], Vn[g.faces[:, 2]]
        def ang(p, q, r):
            u = q - p; v = r - p; return np.degrees(np.arccos(np.clip((u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-12), -1, 1)))
        mina = np.minimum(np.minimum(ang(A_, B_, C_), ang(B_, C_, A_)), ang(C_, A_, B_))
        near = np.linalg.norm(cz_all[:, :2] - nk[:2], axis=1) < 0.30
        sl = keep & near & (cz_all[:, 2] > P(t, "clavicle_l")[2] - 0.10) & bset[g.faces].any(1) & (mina < 14)
        return keep & ~sl, int(sl.sum())
    # small loose islands near the neck (leftover chin / neck skin with stubble or shadow): removed; the clothes are one big piece
    import scipy.sparse as sp_
    from scipy.sparse.csgraph import connected_components as cc_
    from scipy.spatial import cKDTree as KD_
    grp = np.arange(len(g.verts)); prs = KD_(g.verts).query_pairs(1e-5, output_type="ndarray")
    for a_, b_ in prs: grp[max(a_, b_)] = min(grp[a_], grp[b_])
    Fw = grp[g.faces]; Fk = Fw[keep]; n_ = len(g.verts)
    A_ = sp_.coo_matrix((np.ones(3 * len(Fk)), (np.r_[Fk[:, 0], Fk[:, 1], Fk[:, 2]], np.r_[Fk[:, 1], Fk[:, 2], Fk[:, 0]])), shape=(n_, n_))
    _, lab_ = cc_(A_, directed=False); fl_ = np.full(len(g.faces), -1); fl_[keep] = lab_[Fw[keep][:, 0]]
    cnt_ = np.bincount(fl_[keep]); small = keep & (cnt_[np.maximum(fl_, 0)] < 0.01 * keep.sum())
    upper = (cz_all[:, 2] > P(t, "clavicle_l")[2] - 0.10)
    isl = small & upper
    for c_ in np.unique(fl_[isl]):   # drop the whole island only if all of it is in the upper region
        m_ = fl_ == c_
        if (m_ & ~upper).any(): isl &= ~m_
    keep &= ~isl; print("loose islands near the neck removed: %d triangles" % isl.sum())
    ns = 0
    for _ in range(3 if os.environ.get('SLIVERS') else 0):
        keep, ns = sliver_round(keep)
    print("slivers dropped along the cut: last round %d" % ns)
    Fk_ = g.faces[keep]
    E_ = np.sort(np.concatenate([Fk_[:, [0, 1]], Fk_[:, [1, 2]], Fk_[:, [2, 0]]]), 1); ue_, ce_ = np.unique(E_, axis=0, return_counts=True)
    bv = np.unique(ue_[ce_ == 1]); P_ = Vn[bv]
    nb_ = bv[(np.linalg.norm(P_[:, :2] - nk[:2], axis=1) < 0.30) & (P_[:, 2] > P(t, "clavicle_l")[2] - 0.06)]
    if len(nb_) > 8 and os.environ.get('SMOOTH_COLLAR'):
        ang = np.arctan2(Vn[nb_, 0] - nk[0], Vn[nb_, 1] - nk[1]); o_ = np.argsort(ang); a_ = ang[o_]; z_ = Vn[nb_, 2][o_]; r_ = np.linalg.norm(Vn[nb_, :2] - nk[:2], axis=1)[o_]
        def circ_smooth(v, a, w=0.35):
            out = np.empty_like(v)
            for i in range(len(v)):
                d = np.angle(np.exp(1j * (a - a[i]))); wt = np.exp(-(d / w) ** 2); out[i] = (wt * v).sum() / wt.sum()
            return out
        zs_ = circ_smooth(z_, a_); rs_ = circ_smooth(r_, a_)
        idx_ = nb_[o_]; dirn = (Vn[idx_, :2] - nk[:2]) / (np.linalg.norm(Vn[idx_, :2] - nk[:2], axis=1, keepdims=True) + 1e-9)
        Vn[idx_, 2] = zs_; Vn[idx_, :2] = nk[:2] + dirn * rs_[:, None]
        print("collar edge smoothed: %d points" % len(nb_))
    F = g.faces[keep]; UV = g.uv[keep]
    with open(os.path.join(out, stem + ".obj"), "w") as f:
        f.write("mtllib %s.mtl\nusemtl m0\n" % stem)
        for v in Vn: f.write("v %.6f %.6f %.6f\n" % (v[0], v[2], -v[1]))   # OBJ is Y-up: the reader maps (x, y, z) -> (x, -z, y)
        # shared texture coordinates (12 Nov): one vt per distinct UV, so the reader only splits vertices at real UV seams;
        # a vt per corner split every triangle apart and Unreal shaded the suits flat / faceted
        uq, inv = np.unique(np.round(UV.reshape(-1, 2), 6), axis=0, return_inverse=True); inv = inv.reshape(-1, 3)
        for u in uq: f.write("vt %.6f %.6f\n" % (u[0], u[1]))
        for tri, ti in zip(F, inv):
            f.write("f %d/%d %d/%d %d/%d\n" % (tri[0] + 1, ti[0] + 1, tri[1] + 1, ti[1] + 1, tri[2] + 1, ti[2] + 1))
    open(os.path.join(out, stem + ".mtl"), "w").write("newmtl m0\nmap_Kd %s.png\n" % stem)
    cv2.imencode(".png", np.dstack([img, alpha]))[1].tofile(os.path.join(out, stem + ".png"))   # RGBA: see-through painted skin; print("written", os.path.join(out, stem + ".obj"))
