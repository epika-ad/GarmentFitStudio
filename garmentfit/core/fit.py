"""Fit a garment onto a rigged body (ported from the GarmentFit prototype gf_fit.py; fitting logic unchanged).

Steps: align (similarity transform from the coverage hint), optional sleeve alignment, slim, optional skeleton pose fit,
robust skin-weight transfer, unpose, smooth collision push, QA in 4 stress poses, web/flap/shoe removal.
"""
import time
from types import SimpleNamespace

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.optimize import least_squares, minimize
from scipy.sparse import coo_matrix, diags, identity
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation as Rot

DEFAULTS = dict(top_at=None, sleeve_tube=0.12, flap=9.0, sleeve_slim=1.0, slim=1.0, sleeve_align=False, arms_only=False,
                cover="neck:ankle", yaw="0", margin=0.004, posefit="skeleton", nocollide=False, drop_feet=False, influences=6, uniform=False, freeze_torso=False)


def fit(body, garm_v, garm_f, log=print, **opts):
    """body: fbx_read.Body; garm_v/garm_f: garment in fit space. Options as DEFAULTS. Returns a dict (see the end)."""
    A = SimpleNamespace(**{**DEFAULTS, **opts})
    _log = log
    T0 = time.time()
    def log(*a): _log("[%5.1fs] " % (time.time() - T0) + " ".join(str(x) for x in a))

    BV, BF, WI, WV = body.verts, body.faces, body.w_idx, body.w_val
    BONES = list(body.bones); PAR = body.parents; REST = body.rest
    GV0, GF = garm_v, garm_f
    BIX = {n: i for i, n in enumerate(BONES)}; NB = len(BONES)
    HEAD = REST[:, :3, 3]

    def mesh_normals(v, f):
        """area-weighted vertex normals, flipped as a whole so most point away from the mesh centre (UE/FBX meshes keep a
        consistent winding; per-face 'repair' on open AI meshes does more harm than good)."""
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        n = np.zeros_like(v)
        for k in range(3): np.add.at(n, f[:, k], fn)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        c = v.mean(0)
        return n if np.mean(np.sum(n * (v - c), 1) > 0) >= 0.5 else -n
    def is_part(names, keys): return np.array([any(k in n for k in keys) for n in names])
    dom = np.array([BONES[i] for i in WI[:, 0]])
    EXCL = is_part(dom, ("hand", "thumb", "index", "middle", "ring", "pinky", "foot", "ball", "toe", "head", "neck", "metacarpal", "wrist"))
    NODONOR = is_part(dom, ("hand", "thumb", "index", "middle", "ring", "pinky", "head", "metacarpal", "wrist"))
    BN = mesh_normals(BV, BF)
    btree = cKDTree(BV)

    # ---------------- 1. align ----------------
    GN0 = mesh_normals(GV0, GF)
    gh = np.ptp(GV0[:, 2])
    # 2 Dec: centre on the lowest 30 % (legs / hem): capes and shoulder drapes hang to one side and pulled the old median
    # centre up to 10 cm sideways (one trouser leg between the legs, the other beside the body).
    low = GV0[:, 2] < GV0[:, 2].min() + 0.30 * gh
    gc = np.array([np.median(GV0[low, 0]), np.median(GV0[low, 1]), GV0[:, 2].min()])
    rng = np.random.default_rng(0)
    gsub = rng.choice(len(GV0), min(2500, len(GV0)), replace=False)
    def gxf(p, s, t, yaw, sxy=1.0):
        c, si = np.cos(yaw), np.sin(yaw); q = (p - gc) * s; q[:, :2] *= sxy
        return np.stack([c * q[:, 0] - si * q[:, 1], si * q[:, 0] + c * q[:, 1], q[:, 2]], 1) + t
    def nxf(n, yaw, sxy=1.0):
        c, si = np.cos(yaw), np.sin(yaw); n = n / np.array([sxy, sxy, 1.0]); n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
        return np.stack([c * n[:, 0] - si * n[:, 1], si * n[:, 0] + c * n[:, 1], n[:, 2]], 1)
    def tmean(d, frac): d = np.sort(d); return d[: max(1, int(len(d) * frac))].mean()
    def align_score(prm, yaw):
        s, tx, ty, tz, sxy = prm
        g = gxf(GV0[gsub], s, np.array([tx, ty, tz]), yaw, sxy)
        d1, _ = btree.query(g)
        inr = (BV[:, 2] > g[:, 2].min() + 0.02) & (BV[:, 2] < g[:, 2].max() - 0.02) & ~EXCL
        if inr.sum() < 50: return 9.0
        bs = np.where(inr)[0]; bs = bs[:: max(1, len(bs) // 2500)]
        d2, jn = cKDTree(g).query(BV[bs])
        out = np.maximum(0.0, np.sum((BV[bs] - g[jn]) * nxf(GN0[gsub][jn], yaw, sxy), 1))
        return tmean(d1, 0.7) + tmean(d2, 0.7) + 1.0 * out.mean()
    H = {n: HEAD[BIX[n]] for n in BONES}
    LAND = {"jaw": H["head"][2] - 0.03, "neck": H["neck_01"][2] + 0.035, "shoulder": H["upperarm_l"][2] + 0.04, "chest": H["spine_04"][2],
            "waist": H["spine_01"][2] + 0.04, "hip": H["pelvis"][2], "thigh": (H["pelvis"][2] + H["calf_l"][2]) / 2, "knee": H["calf_l"][2], "ankle": H["foot_l"][2] + 0.01, "floor": BV[:, 2].min()}
    ct, cb = A.cover.split(":")
    FREE = cb == "auto"           # only the top is known (a shirt or jacket): the fit picks the size, top pinned
    z_top = LAND[ct]; z_bot = LAND["thigh"] if FREE else LAND[cb]; s0 = (z_top - z_bot) / gh
    bc = BV[~EXCL & (BV[:, 2] > z_bot) & (BV[:, 2] < z_top)].mean(0)
    # 2 Dec: width from the trouser legs. A cape or drape makes the garment look wide, the width search then squeezed the
    # whole garment and both trouser legs landed on one leg. If the bottom splits into two legs, their spacing must match the body's.
    LEGW = None
    lowp = GV0[GV0[:, 2] < GV0[:, 2].min() + 0.25 * gh]
    if len(lowp) > 200:
        xs = np.sort(lowp[:, 0] - gc[0]); gaps = np.diff(xs); k = int(np.argmax(gaps[len(xs) // 5: -len(xs) // 5])) + len(xs) // 5 if len(xs) > 10 else 0
        if k and gaps[k] > 0.08 * np.ptp(xs):
            gl, gr = np.median(xs[:k + 1]), np.median(xs[k + 1:])
            bl = BV[(BV[:, 2] > LAND["ankle"] + 0.05) & (BV[:, 2] < LAND["knee"]) & ~EXCL]
            bxl, bxr = np.median(bl[bl[:, 0] < 0, 0]), np.median(bl[bl[:, 0] > 0, 0])
            LEGW = (bxr - bxl) / max(gr - gl, 1e-6)       # = s * sxy needed
            log("legs: garment leg spacing %.3f, body %.3f -> width locked to the legs" % (gr - gl, bxr - bxl))
    def bounded(x, yaw):
        tol = 0.25 if FREE else 0.04
        pen = max(0.0, abs(x[0] / s0 - 1) - tol) * 100 + max(0.0, 0.8 - x[4]) * 50 + max(0.0, x[4] - 1.6) * 50
        if A.uniform: pen += abs(x[4] - 1.0) * 1000      # one scale for all three axes: the garment keeps its proportions
        if FREE:
            pen += max(0.0, abs(x[3] + gh * x[0] - z_top) - 0.015) * 100
            pen += (max(0.0, 0.95 - x[4]) + max(0.0, x[4] - 1.12)) * 200    # keep the garment's own proportions
        if LEGW is not None: pen += abs(x[0] * x[4] / LEGW - 1) * 40
        return align_score(x, yaw) + pen
    # 14 Nov: default yaw "0". In 327 fits "auto" chose 180 twice (W07 dress, SouthA), both wrong: every Tripo/UE source faces front.
    # refine every candidate facing and keep the best FINAL score (the coarse grid alone picked the back for the folk dress)
    res, YAW = None, None
    for yaw in ([0.0, np.pi] if A.yaw == "auto" else [np.radians(float(A.yaw))]):
        best = (9e9, None)
        for f in ((0.8, 0.9, 1.0, 1.1, 1.2) if FREE else (0.98, 1.0, 1.02)):
            for w in ((1.0,) if A.uniform else (1.0, 1.08) if FREE else (0.9, 1.0, 1.1, 1.2, 1.3)):
                prm = (s0 * f, bc[0], bc[1], (z_top - gh * s0 * f) if FREE else (z_bot - (f - 1) * gh * s0 * 0.5), w)
                sc = align_score(prm, yaw)
                if sc < best[0]: best = (sc, prm)
        r = minimize(bounded, np.array(best[1]), args=(yaw,), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 900})
        if A.yaw == "auto": log("align: yaw %d -> score %.4f" % (np.degrees(yaw), r.fun))
        if res is None or r.fun < res.fun: res, YAW = r, yaw
    S_, TX, TY, TZ, SXY = res.x
    GV = gxf(GV0, S_, np.array([TX, TY, TZ]), YAW, SXY)
    GN = mesh_normals(GV, GF)
    log("align: cover %s, scale %.3f, width x%.3f, yaw %d, t (%.3f %.3f %.3f), score %.4f" % (A.cover, S_, SXY, np.degrees(YAW), TX, TY, TZ, res.fun))

    if A.top_at is not None:
        dz = (H["neck_01"][2] + A.top_at) - GV[:, 2].max(); GV = GV.copy(); GV[:, 2] += dz
        log("top: moved %.1f cm so the top sits %.1f cm above neck_01" % (100 * dz, 100 * A.top_at))
    if A.slim != 1.0:
        cl = BV[~EXCL & (BV[:, 2] > H["pelvis"][2]) & (BV[:, 2] < H["neck_01"][2])][:, :2].mean(0)
        GV = GV.copy(); GV[:, :2] = cl + (GV[:, :2] - cl) * A.slim
        log("slim: width and depth x%.2f" % A.slim)
    SLEEVE = np.zeros(len(GV), bool)
    if A.sleeve_align:
        for side in "lr":
            Sj = H["upperarm_" + side]; Hj = H["hand_" + side]; sg = np.sign(Sj[0] - H["pelvis"][0]) or 1.0
            out_ = sg * (GV[:, 0] - Sj[0])
            _, nb_ = btree.query(GV); ndom = dom[nb_]
            upper = is_part(ndom, ("arm", "hand", "clavicle", "spine_04", "spine_05", "neck", "thumb", "index", "middle", "ring", "pinky", "wrist"))
            sel = (out_ > 0.06) & (GV[:, 2] < Sj[2] + 0.06) & upper   # only cloth whose nearest skin is arm/shoulder (a wide skirt is not a sleeve)
            if sel.sum() < 50: continue
            P = GV[sel] - Sj
            ax0 = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
            if np.dot(ax0, P.mean(0)) < 0: ax0 = -ax0
            tt = P @ ax0; cuff = P[tt > np.quantile(tt, 0.93)].mean(0)  # sleeve line = shoulder -> cuff centre (PCA leaned toward the fat sleeve top)
            ax = cuff / np.linalg.norm(cuff)
            arm = (Hj - Sj) / np.linalg.norm(Hj - Sj)
            rv = np.cross(ax, arm); sn = np.linalg.norm(rv); ang = np.arctan2(sn, np.dot(ax, arm))
            R = Rot.from_rotvec(rv / max(sn, 1e-9) * ang).as_matrix() if sn > 1e-6 else np.eye(3)
            t = (GV - Sj) @ ax
            k = np.clip((np.linalg.norm(Hj - Sj) + 0.015) / max(t[sel].max(), 1e-3), 0.85, 1.35)
            w = np.clip((out_ - 0.0) / 0.10, 0, 1) * (GV[:, 2] < Sj[2] + 0.10) * upper
            if A.sleeve_tube:
                # the whole sleeve tube moves as one piece (inner side too): flood fill over the mesh from the cuff, staying near the
                # sleeve's own axis; weight ramps in along the sleeve from the shoulder seam (an x-distance weight left the sleeve's inner
                # side behind and stretched it into a flap)
                rad = np.linalg.norm((GV - Sj) - np.outer(t, ax), axis=1)
                ok_ = (t > -0.02) & (rad < A.sleeve_tube) & (GV[:, 2] < Sj[2] + 0.10)
                seed = ok_ & (t > 0.75 * t[sel].max())
                if not hasattr(A, "_adj"):
                    ee = np.vstack([GF[:, [0, 1]], GF[:, [1, 2]], GF[:, [2, 0]]]); A._adj = coo_matrix((np.ones(len(ee)), (ee[:, 0], ee[:, 1])), shape=(len(GV), len(GV))).tocsr(); A._adj = A._adj + A._adj.T
                tube = seed.copy()
                for _ in range(400):
                    nxt = (np.asarray(A._adj @ tube.astype(float)).ravel() > 0) & ok_ & ~tube
                    if not nxt.any(): break
                    tube |= nxt
                # vertices welded at the same spot as tube vertices (split UV seams) join too
                tw = cKDTree(GV[tube]).query(GV)[0] < 1e-4; tube |= tw & ok_
                w = tube * np.clip(t / 0.10, 0, 1)
                for _ in range(4): w = 0.5 * w + 0.5 * np.asarray(A._adj @ w).ravel() / np.maximum(np.asarray(A._adj.sum(1)).ravel(), 1)
                w = np.where(tube, w, w * (t > 0))
                log("sleeve %s: tube %d verts moved as one piece" % (side, int(tube.sum())))
            D = GV - Sj
            Dn = (D + np.outer(np.clip(t, 0, None) * (k - 1), ax)) @ R.T
            GV = GV + w[:, None] * (Dn + Sj - GV)
            # centre the sleeve on the arm along its length: per slice along the arm, the sleeve's centre is moved onto the arm line
            L_ = np.linalg.norm(Hj - Sj); tA = (GV - Sj) @ arm
            sl = (w > 0.5) & (tA > 0.05) & (tA < L_ + 0.05)
            nb = 12; edges_ = np.linspace(0.05, L_ + 0.05, nb + 1); offs = np.zeros((nb, 3)); ok_ = np.zeros(nb, bool)
            for bi in range(nb):
                m_ = sl & (tA >= edges_[bi]) & (tA < edges_[bi + 1])
                if m_.sum() < 20: continue
                c_ = GV[m_].mean(0) - Sj; c_ = c_ - np.dot(c_, arm) * arm; offs[bi] = c_; ok_[bi] = True
            if ok_.any():
                xs_ = (edges_[:-1] + edges_[1:]) / 2
                for d in range(3): offs[:, d] = np.interp(xs_, xs_[ok_], offs[ok_, d])
                offs = np.array([offs[max(0, i - 1):i + 2].mean(0) for i in range(nb)])
                sh = np.stack([np.interp(np.clip(tA, xs_[0], xs_[-1]), xs_, offs[:, d]) for d in range(3)], 1)
                ramp = np.clip((tA - 0.02) / 0.10, 0, 1) * w
                GV = GV - ramp[:, None] * sh
            if A.sleeve_slim != 1.0:  # narrower sleeves: radial distance from the arm line scaled (fading in from the shoulder)
                tS = (GV - Sj) @ arm; radv = (GV - Sj) - np.outer(tS, arm)
                k_ = 1 - (1 - A.sleeve_slim) * w * np.clip((tS - 0.04) / 0.08, 0, 1)
                GV = Sj + np.outer(tS, arm) + radv * k_[:, None]
            # the arm must be inside the sleeve all round: per slice along the arm and 24 directions around it, sleeve points closer to the
            # arm line than the body's own arm surface (+1.2 cm) are moved out radially; the push is smoothed over neighbours
            tA = (GV - Sj) @ arm; Lx = np.linalg.norm(Hj - Sj)
            e1 = np.cross(arm, [0, 1.0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(arm, e1)
            def polar(Pt):
                t = (Pt - Sj) @ arm; d = (Pt - Sj) - np.outer(t, arm); return t, np.linalg.norm(d, axis=1), np.arctan2(d @ e2, d @ e1), d
            bt, br, ba, _ = polar(BV)
            ARMDOM = is_part(dom, ("upperarm", "lowerarm", "elbow")) & np.array([d_.endswith("_" + side) for d_ in dom])
            armb = ARMDOM & (bt > 0.04) & (bt < Lx) & (br < 0.09) & ~EXCL  # the arm itself only (chest/back near the shoulder made sleeves balloon)
            NS, NA_ = 14, 24; ti_ = lambda t: np.clip(((t - 0.04) / (Lx - 0.04) * NS).astype(int), 0, NS - 1); ai_ = lambda a: ((a + np.pi) / (2 * np.pi) * NA_).astype(int) % NA_
            RB = np.zeros((NS, NA_))
            np.maximum.at(RB, (ti_(bt[armb]), ai_(ba[armb])), br[armb])
            for _ in range(2): RB = np.maximum(RB, np.maximum(np.roll(RB, 1, 1), np.roll(RB, -1, 1)))
            gt, gr, ga, gd = polar(GV)
            sv = (w > 0.3) & (gt > 0.06) & (gt < Lx + 0.02)
            need = RB[ti_(gt), ai_(ga)] + 0.018
            # one push per cell (slice x direction): every cloth layer in a cell moves by the SAME amount, so inner and outer walls of
            # the sleeve keep their order (per-point pushes moved the inner wall out through the outer one)
            cti, cai = ti_(gt), ai_(ga)
            CP = np.zeros((NS, NA_))
            m_ = sv & (RB[cti, cai] > 0)
            # only sleeve cloth that lies around the arm (within 13 cm of the arm line, not the coat body beside it) sets the push,
            # and one cell never pushes more than 3 cm (larger gaps are the armpit/torso, not a too-tight sleeve)
            m_ = m_ & (gr < 0.13)
            np.maximum.at(CP, (cti[m_], cai[m_]), np.minimum(np.maximum(need[m_] - gr[m_], 0), 0.03))
            for _ in range(2):  # soften between cells (around and along the arm)
                CP = np.maximum(CP, 0.6 * np.maximum(np.roll(CP, 1, 1), np.roll(CP, -1, 1)))
                CP = np.maximum(CP, 0.6 * np.maximum(np.vstack([CP[:1], CP[:-1]]), np.vstack([CP[1:], CP[-1:]])))
            # smooth (bilinear, wrapping around the arm) lookup of the cell pushes, so neighbouring points never get different pushes
            ft = np.clip((gt - 0.04) / (Lx - 0.04) * NS - 0.5, 0, NS - 1); fa = ((ga + np.pi) / (2 * np.pi) * NA_ - 0.5) % NA_
            t0 = np.floor(ft).astype(int); t1 = np.minimum(t0 + 1, NS - 1); wt = ft - t0
            a0 = np.floor(fa).astype(int) % NA_; a1 = (a0 + 1) % NA_; wa = fa - np.floor(fa)
            CPs = CP.copy()
            for _ in range(2): CPs = 0.5 * CPs + 0.25 * (np.roll(CPs, 1, 1) + np.roll(CPs, -1, 1))
            CPs = np.maximum(CPs, 0)
            bil = (CPs[t0, a0] * (1 - wt) * (1 - wa) + CPs[t1, a0] * wt * (1 - wa) + CPs[t0, a1] * (1 - wt) * wa + CPs[t1, a1] * wt * wa)
            push = np.where(sv & (gr < 0.16), bil * 1.15, 0.0) * np.clip((gt - 0.06) / 0.06, 0, 1)
            dirn = gd / np.maximum(gr, 1e-6)[:, None]
            GV = GV + dirn * push[:, None]
            SLEEVE |= w > 0.01
            log("sleeve %s: rounded out around the arm (%d points moved, max %.1f cm)" % (side, int((push > 0).sum()), 100 * push.max()))
            log("sleeve %s: turned %.0f deg onto the arm, length x%.2f, centred (max shift %.1f cm)" % (side, np.degrees(ang), k, 100 * np.linalg.norm(offs, axis=1).max() if ok_.any() else 0))
        GN = mesh_normals(GV, GF)
    # ---------------- skeleton helpers ----------------
    def fk(theta_d):
        """world-space delta transform per bone: rotation about each posed joint, propagated to children.
        theta_d: {bone index: rotation vector (world)}"""
        Dm = np.tile(np.eye(4), (NB, 1, 1))
        for b in range(NB):
            p = PAR[b]; Pm = Dm[p] if p >= 0 else np.eye(4)
            rv = theta_d.get(b)
            if rv is not None and np.any(rv != 0):
                h = Pm[:3, :3] @ HEAD[b] + Pm[:3, 3]
                R = Rot.from_rotvec(rv).as_matrix(); L = np.eye(4); L[:3, :3] = R; L[:3, 3] = h - R @ h
                Dm[b] = L @ Pm
            else:
                Dm[b] = Pm
        return Dm
    def skin(Dm, V, WIx, WVx):
        M = np.einsum("nk,nkij->nij", WVx, Dm[np.maximum(WIx, 0)] * (WIx >= 0)[..., None, None])
        return np.einsum("nij,nj->ni", M[:, :3, :3], V) + M[:, :3, 3]
    def child_of(n, ch):
        return BIX[ch] if ch in BIX else None
    POSE = [b for b in ["spine_01", "spine_03", "spine_05", "clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r",
                        "thigh_l", "thigh_r", "calf_l", "calf_r"] if b in BIX]
    CHILD = {"spine_01": "spine_03", "spine_03": "spine_05", "spine_05": "neck_01", "clavicle_l": "upperarm_l", "clavicle_r": "upperarm_r",
             "upperarm_l": "lowerarm_l", "upperarm_r": "lowerarm_r", "lowerarm_l": "hand_l", "lowerarm_r": "hand_r",
             "thigh_l": "calf_l", "thigh_r": "calf_r", "calf_l": "foot_l", "calf_r": "foot_r"}
    SEGS = [("pelvis", "spine_01"), ("spine_01", "spine_03"), ("spine_03", "spine_05"), ("spine_05", "neck_01"),
            ("clavicle_l", "upperarm_l"), ("clavicle_r", "upperarm_r"), ("upperarm_l", "lowerarm_l"), ("upperarm_r", "lowerarm_r"),
            ("lowerarm_l", "hand_l"), ("lowerarm_r", "hand_r"), ("thigh_l", "calf_l"), ("thigh_r", "calf_r"),
            ("calf_l", "foot_l"), ("calf_r", "foot_r"), ("pelvis", "thigh_l"), ("pelvis", "thigh_r")]
    SEGS = [(BIX[a], BIX[b]) for a, b in SEGS if a in BIX and b in BIX]
    # swing-only parameterisation: 2 dof per bone, perpendicular to the bone (no twist about its own length)
    SW = []
    for b in POSE:
        ax = HEAD[BIX[CHILD[b]]] - HEAD[BIX[b]]; ax /= np.linalg.norm(ax)
        u = np.cross(ax, [0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.cross(ax, [1.0, 0, 0]); u /= np.linalg.norm(u); v = np.cross(ax, u)
        SW.append((u, v))
    REG = np.array([[1.2 if b.startswith("spine") else 1.0 if b.startswith("clavicle") else 0.04] * 2 for b in POSE]).ravel()
    def theta_dict(p):
        return {BIX[b]: p[2 * i] * SW[i][0] + p[2 * i + 1] * SW[i][1] for i, b in enumerate(POSE)}
    def joints(Dm, idx):
        return np.einsum("nij,nj->ni", Dm[idx, :3, :3], HEAD[idx]) + Dm[idx, :3, 3]
    def seg_dist(P, A_, B_):
        """distance from points P (n,3) to segments A_-B_ (m,3) -> (n,m)"""
        AB = B_ - A_; L2 = np.maximum((AB ** 2).sum(1), 1e-9)
        t = np.clip(((P[:, None, :] - A_[None]) * AB[None]).sum(2) / L2[None], 0, 1)
        Q = A_[None] + t[..., None] * AB[None]
        return np.linalg.norm(P[:, None, :] - Q, axis=2)

    # ---------------- garment medial points (centre lines of sleeves, trouser legs, torso) ----------------
    gm = trimesh.Trimesh(GV, GF, process=False)
    org = GV - GN * 0.001; dirs = -GN
    loc, ri, ti = gm.ray.intersects_location(org, dirs, multiple_hits=False)
    t_ = np.linalg.norm(loc - org[ri], axis=1)
    fn = gm.face_normals[ti]
    fn = fn if np.mean(np.sum(fn * (gm.triangles_center[ti] - GV.mean(0)), 1) > 0) > 0.5 else -fn
    # the hit must be the OPPOSITE wall (facing back toward the ray origin) of a tube 3-45 cm across
    opp = np.sum(fn * GN[ri], 1) < -0.2
    keep = opp & (t_ > 0.03) & (t_ < 0.45)
    VMED = np.full((len(GV), 3), np.nan)
    VMED[ri[keep]] = org[ri][keep] + dirs[ri][keep] * (t_[keep] / 2)[:, None]
    MED = VMED[~np.isnan(VMED[:, 0])]
    if len(MED) > 6000: MED = MED[rng.choice(len(MED), 6000, replace=False)]
    theta = np.zeros(2 * len(POSE))
    if A.posefit == "skeleton":
        log("medial points: %d (from %d rays)" % (len(MED), len(GV)))
        medtree = cKDTree(MED)
        SEG_A = np.array([a for a, b in SEGS]); SEG_B = np.array([b for a, b in SEGS])
        # which limb segments the garment actually covers (a medial point within 18 cm of the segment's mid point at rest,
        # allowing for a different limb pose: tested on the closest medial point to the whole segment)
        samp = np.linspace(0.1, 0.9, 7)
        def seg_samples(Dm):
            Pa = joints(Dm, SEG_A); Pb = joints(Dm, SEG_B)
            return (Pa[:, None, :] + samp[None, :, None] * (Pb - Pa)[:, None, :]).reshape(-1, 3), Pa, Pb
        def resid(p):
            Dm = fk(theta_dict(p))
            S, Pa, Pb = seg_samples(Dm)
            d_med = seg_dist(MED, Pa[SEG_USE], Pb[SEG_USE]).min(1)  # medial points onto the (covered) skeleton
            d_seg, _ = medtree.query(S)                           # covered bone samples inside the garment's tubes
            return np.concatenate([d_med * 1.0, np.minimum(d_seg, 0.25) * 0.6 * COVER_W, REG * p * 0.05])
        COVER_W = np.ones(len(SEGS) * len(samp))
        S_r, _, _ = seg_samples(fk({}))
        dd0, _ = medtree.query(S_r)
        seg_cov = np.array([np.median(dd0[k * len(samp):(k + 1) * len(samp)]) for k in range(len(SEGS))])
        # a limb whose garment tube is missing entirely (sleeveless vest, shorts) is not pulled toward the garment
        for k, (a, b) in enumerate(SEGS):
            nm = BONES[a]
            if nm.startswith(("lowerarm", "upperarm", "calf", "thigh")) and seg_cov[k] > 0.30: COVER_W[k * len(samp):(k + 1) * len(samp)] = 0.0
        log("limb coverage (median distance bone->garment tube, m): " + ", ".join("%s %.2f" % (BONES[a], seg_cov[k]) for k, (a, b) in enumerate(SEGS)))
        # limbs the garment doesn't cover at all (a shirt's legs, a vest's arms) are frozen at rest: the medial points of a long shirt
        # tail must not pull a leg up into it, and those bones are not posed
        FROZEN = set()
        for k, (a, b) in enumerate(SEGS):
            nm = BONES[a]
            if nm.startswith(("thigh", "calf", "upperarm", "lowerarm")) and seg_cov[k] > 0.30: FROZEN.add(nm)
        if A.arms_only: FROZEN |= {b for b in POSE if b.startswith(("spine", "clavicle", "thigh", "calf"))}
        if A.freeze_torso: FROZEN |= {b for b in POSE if b.startswith(("spine", "thigh", "calf"))}   # straight spine and legs; collarbones and arms free
        for nm in list(FROZEN):
            side = nm[-2:]
            if nm.startswith("thigh"): FROZEN.add("calf" + side)
            if nm.startswith("upperarm"): FROZEN.add("lowerarm" + side)
        SEG_USE = np.array([not (BONES[a] in FROZEN or (BONES[a] == "pelvis" and BONES[b] in FROZEN)) for a, b in SEGS])
        REG = REG.copy()
        for i, b in enumerate(POSE):
            if b in FROZEN: REG[2 * i: 2 * i + 2] = 200.0
        if FROZEN: log("frozen (not covered by the garment): " + ", ".join(sorted(FROZEN)))
        cost = lambda p: float(np.sum(least_squares_loss(resid(p))))
        def least_squares_loss(r, f=0.03): return 2 * f * f * (np.sqrt(1 + (r / f) ** 2) - 1)
        # coarse grid per limb root (2 swing angles), then the elbow / knee bend
        for root in ("upperarm_l", "upperarm_r", "thigh_l", "thigh_r", "lowerarm_l", "lowerarm_r", "calf_l", "calf_r"):
            if root not in POSE or root in FROZEN: continue
            i = POSE.index(root); bestc, bestv = cost(theta), theta[2 * i: 2 * i + 2].copy()
            rngA = np.radians(np.arange(-80, 81, 10)) if root.startswith(("upperarm", "lowerarm")) else np.radians(np.arange(-50, 51, 10))
            if A.arms_only: rngA = np.radians(np.arange(-35, 36, 5))
            for a in rngA:
                for b in rngA:
                    t2 = theta.copy(); t2[2 * i] = a; t2[2 * i + 1] = b
                    c = cost(t2)
                    if c < bestc: bestc, bestv = c, np.array([a, b])
            theta[2 * i: 2 * i + 2] = bestv
        if A.arms_only:  # arms-only: keep the bounded grid result (the free solver swung the arms out of the body on a shirt)
            class _S: pass
            sol = _S(); sol.cost = cost(theta)
        else:
            if A.freeze_torso:   # hard freeze: only the free (arm) angles are solved, frozen bones stay exactly at rest
                free = np.array([b not in FROZEN for b in POSE for _ in (0, 1)])
                th0 = theta.copy(); th0[~free] = 0.0
                def resid_f(q):
                    t = th0.copy(); t[free] = q; return resid(t)
                names_f = [b for b in POSE for _ in (0, 1) if b not in FROZEN]
                lim = np.array([0.26 if b.startswith("clavicle") else 2.0 for b in names_f])     # collarbones at most 15 deg
                x0 = np.clip(th0[free], -lim + 1e-6, lim - 1e-6)
                sol = least_squares(resid_f, x0, loss="soft_l1", f_scale=0.03, diff_step=1e-3, max_nfev=400, x_scale=0.3, bounds=(-lim, lim))
                theta = th0.copy(); theta[free] = sol.x
            else:
                sol = least_squares(resid, theta, loss="soft_l1", f_scale=0.03, diff_step=1e-3, max_nfev=400, x_scale=0.3)
                theta = sol.x
        log("skeleton fit: cost %.4f -> swing (deg) %s" % (sol.cost, ", ".join("%s %.0f" % (b, np.degrees(np.linalg.norm(theta[2 * i: 2 * i + 2]))) for i, b in enumerate(POSE))))
    DmP = fk(theta_dict(theta))
    PB = skin(DmP, BV, WI, WV); PBN = mesh_normals(PB, BF)

    # ---------------- 3. weight transfer ----------------
    used = np.unique(WI[WI >= 0]); col = np.full(NB, -1); col[used] = np.arange(len(used))
    Wbody = np.zeros((len(BV), len(used)), np.float32)
    for s8 in range(WI.shape[1]):
        okk = WI[:, s8] >= 0
        Wbody[np.where(okk)[0], col[WI[okk, s8]]] += WV[okk, s8]
    donor = np.where(~NODONOR)[0]
    K = 10
    dist, j = cKDTree(PB[donor]).query(GV, K); j = donor[j]
    vec = GV[:, None, :] - PB[j]; nd = np.linalg.norm(vec, axis=2) + 1e-9
    facing = np.sum(vec / nd[..., None] * PBN[j], 2) > -0.25
    sig = np.maximum(nd[:, :1], 0.01) * 1.5
    alpha = np.exp(-(nd / sig) ** 2) * np.where(facing, 1.0, 0.05); alpha /= alpha.sum(1, keepdims=True)
    Wg = np.einsum("nk,nkb->nb", alpha, Wbody[j]).astype(np.float64)
    # graph over the garment surface + links between parallel stacked layers
    e = np.vstack([GF[:, [0, 1]], GF[:, [1, 2]], GF[:, [2, 0]]])
    n = len(GV)
    Adj = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr(); Adj.data[:] = 1.0
    deg = np.asarray(Adj.sum(1)).ravel()
    # parts with no body nearby (long coat tails, fringes, flared hems): weights are inpainted from the attached garment
    far = nd[:, 0] > (0.18 if A.freeze_torso else 0.10)
    if far.any() and (~far).any():
        U = np.where(far)[0]; Kn = np.where(~far)[0]
        Lap = diags(deg) - Adj
        LUU = (Lap[U][:, U] + 1e-4 * identity(len(U))).tocsc()
        Wg[U] = splu(LUU).solve(-(Lap[U][:, Kn] @ Wg[Kn]) + 1e-4 * Wg[U])
    log("weights: %d garment points far from the body inpainted from the attached garment" % far.sum())
    for it in range(4):
        Wg = 0.5 * Wg + 0.5 * (Adj @ Wg) / np.maximum(deg, 1)[:, None]
    LAYER_W = 0.025
    pairs = cKDTree(GV).query_pairs(LAYER_W, output_type="ndarray")
    dl_ = np.linalg.norm(GV[pairs[:, 0]] - GV[pairs[:, 1]], axis=1); gw = np.exp(-(dl_ / (LAYER_W * 0.6)) ** 2)
    Sm = coo_matrix((np.r_[gw, gw, np.ones(n)], (np.r_[pairs[:, 0], pairs[:, 1], np.arange(n)], np.r_[pairs[:, 1], pairs[:, 0], np.arange(n)])), shape=(n, n)).tocsr()
    rs = np.asarray(Sm.sum(1)).ravel()
    for it in range(2):
        Wg = (Sm @ Wg) / rs[:, None]
    Wg = np.clip(Wg, 0, None); Wg /= Wg.sum(1, keepdims=True) + 1e-12
    top = np.argsort(-Wg, 1)[:, :A.influences]
    TW = np.take_along_axis(Wg, top, 1); TW[TW < 0.01] = 0; TW /= TW.sum(1, keepdims=True) + 1e-12
    TI = used[top]
    log("weights: %d bones used, mean %.2f influences" % (len(np.unique(TI[TW > 0])), (TW > 0).sum(1).mean()))

    # ---------------- 4. unpose ----------------
    M = np.einsum("nk,nkij->nij", TW, DmP[TI]); Minv = np.linalg.inv(M)
    GR = np.einsum("nij,nj->ni", Minv[:, :3, :3], GV) + Minv[:, :3, 3]

    # ---------------- 5. collisions (smooth field) ----------------
    for it in range(0 if A.nocollide else 8):
        dd, jj = btree.query(GR); sd = np.sum((GR - BV[jj]) * BN[jj], 1)
        need = np.where((dd < 0.08) & (sd < A.margin), A.margin - sd, 0.0)
        hot = np.where(need > 0)[0]
        if len(hot) == 0: break
        Rr = 0.04 if it < 4 else 0.02
        dvec = BN[jj[hot]] * need[hot, None]
        lists = cKDTree(GR[hot]).query_ball_point(GR, Rr * 1.5)
        disp = np.zeros_like(GR)
        for i, l in enumerate(lists):
            if not l: continue
            l = np.array(l); dl = np.linalg.norm(GR[hot[l]] - GR[i], axis=1); g = np.exp(-(dl / Rr) ** 2)
            disp[i] = (g[:, None] * dvec[l]).sum(0) / g.sum() * np.exp(-(dl.min() / Rr) ** 2) * 1.15
        GR = GR + disp
        log("collision pass %d: %d verts inside the margin (max %.1f mm)" % (it, len(hot), need.max() * 1000))

    # ---------------- 6. QA ----------------
    l0 = np.linalg.norm(GV[e[:, 0]] - GV[e[:, 1]], axis=1); l1 = np.linalg.norm(GR[e[:, 0]] - GR[e[:, 1]], axis=1)
    dd, jj = btree.query(GR); sd = np.sum((GR - BV[jj]) * BN[jj], 1)
    qa = {"rest_stretch_1.5x_%": 100 * np.mean(l1 / (l0 + 1e-9) > 1.5), "rest_inside_body": int(((dd < 0.06) & (sd < 0)).sum())}
    def pose_test(name, rot):
        td = {BIX[b]: np.radians(np.array(v)) for b, v in rot.items() if b in BIX}
        Dm = fk(td)
        G2 = skin(Dm, GR, TI, TW); B2 = skin(Dm, BV, WI, WV); BN2 = mesh_normals(B2, BF)
        r = np.linalg.norm(G2[e[:, 0]] - G2[e[:, 1]], axis=1) / (l1 + 1e-9)
        # garment points that end up inside the posed body (= body poking through the cloth there)
        dd2, j2 = cKDTree(B2).query(G2)
        poke = int(((dd2 < 0.05) & (np.sum((G2 - B2[j2]) * BN2[j2], 1) < -0.002)).sum())
        return 100 * np.mean(r > 1.5), 100 * np.mean(r < 0.6), poke
    TESTS = {"arms_up": {"upperarm_l": (0, 45, 0), "upperarm_r": (0, -45, 0)},
             "arms_forward": {"upperarm_l": (-60, 0, 0), "upperarm_r": (-60, 0, 0), "lowerarm_l": (-40, 0, 0), "lowerarm_r": (-40, 0, 0)},
             "stride": {"thigh_l": (35, 0, 0), "calf_l": (-40, 0, 0), "thigh_r": (-20, 0, 0)},
             "sit": {"thigh_l": (80, 0, 0), "thigh_r": (80, 0, 0), "calf_l": (-85, 0, 0), "calf_r": (-85, 0, 0)}}
    verdict = "PASS"
    log("QA rest: stretched >1.5x %.2f%% of edges, %d garment verts inside the body" % (qa["rest_stretch_1.5x_%"], qa["rest_inside_body"]))
    for nm, rot in TESTS.items():
        st, sq, pk = pose_test(nm, rot); qa[nm] = (st, sq, pk)
        lim = 0.05 if nm == "arms_up" else 0.01          # raised arms always compress the armpit of skinned clothing a little
        flag = "ok" if st < 3 and pk < lim * len(GR) else "WARN"
        if flag == "WARN": verdict = "WARN"
        log("QA %-12s stretched %.2f%%, squashed %.2f%%, garment verts inside the body %d (%.2f%%)  %s" % (nm, st, sq, pk, 100.0 * pk / len(GR), flag))
    if qa["rest_stretch_1.5x_%"] > 3 or qa["rest_inside_body"] > 50: verdict = "WARN"
    log("QA verdict:", verdict)
    tri_keep = np.ones(len(GF), bool)
    if A.sleeve_align and SLEEVE.any():
        # under-sleeve flaps (an AI mesh welds the sleeve's underside to the bodice side; after the sleeve is turned onto the arm that cloth
        # hangs between arm and torso as a pointed flap): sleeve cloth further than 9 cm from the arm skin and not lying on the torso goes
        ARMV = is_part(dom, ("upperarm", "lowerarm", "hand", "wrist")); TORV = ~ARMV & ~EXCL
        da, _ = cKDTree(BV[ARMV]).query(GR[GF].mean(1)); dt_, _ = cKDTree(BV[TORV]).query(GR[GF].mean(1))
        flap = SLEEVE[GF].any(1) & (da > A.flap) & (dt_ > 0.03)
        tri_keep &= ~flap; log("sleeve flaps: %d triangles removed (cloth > %.0f cm from the arm, off the torso)" % (int(flap.sum()), 100 * A.flap))
    # fused-contact junk (AI meshes weld cuffs to hips, trouser legs together): triangles bridging two body parts far
    # from a real seam, and triangles left stretched >3x, are removed
    tr0 = np.linalg.norm(GV[GF] - GV[GF][:, [1, 2, 0]], axis=2); tr1 = np.linalg.norm(GR[GF] - GR[GF][:, [1, 2, 0]], axis=2)
    web = ((tr1 / (tr0 + 1e-9)).max(1) > 4.0) & ~SLEEVE[GF].any(1)  # aligned sleeves are real cloth, never junk webs
    bridge = np.zeros(len(GF), bool)
    tri_keep &= ~(bridge | web)
    log("removed %d over-stretched web triangles (fused AI-mesh junk)" % web.sum())
    if A.drop_feet:
        footb = np.array([any(k in BONES[b] for k in ("foot", "ball", "toe")) for b in range(NB)])
        fw = (TW * footb[TI]).sum(1); tri_keep &= ~(fw[GF] > 0.5).all(1)   # (&=: the web removal above is kept)
        # socks / shoe uppers left on the lower leg: cloth below mid-calf that hugs the leg skin (within 3 cm) goes too;
        # a skirt hem at that height hangs far from the leg and stays
        zc = (H["calf_l"][2] + H["foot_l"][2]) / 2
        cenR = GR[GF].mean(1); dleg, _ = btree.query(cenR)
        tri_keep &= ~((cenR[:, 2] < zc) & (dleg < 0.03))
        # a skirt / long coat: anything hanging below its hem near the legs (stocking or shoe strips of the AI model) goes
        zk = H["calf_l"][2]; wide = (np.abs(cenR[:, 2] - zk) < 0.08) & (dleg > 0.12)
        if wide.sum() > 200:
            far = dleg > 0.10; hem = np.percentile(cenR[far & (cenR[:, 2] < zk)][:, 2], 3) if (far & (cenR[:, 2] < zk)).sum() > 50 else -9
            strip = (cenR[:, 2] < hem - 0.005) & (dleg < 0.10)
            tri_keep &= ~strip; log("skirt hem at %.2f m: %d strip triangles below it removed" % (hem, int(strip.sum())))
        log("drop feet: removing %d of %d triangles (the garment's shoes)" % ((~tri_keep).sum(), len(GF)))
    return dict(tri_keep=tri_keep, garm_rest=GR, w_idx=TI, w_val=TW, garm_aligned=GV, body_posed=PB, theta=theta,
                pose_bones=list(POSE), align=np.array([S_, TX, TY, TZ, YAW, SXY]), qa=qa, verdict=verdict, sleeve=SLEEVE)

