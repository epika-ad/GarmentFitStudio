"""Shoe fitter: shoes are stiff, so they are never pushed around like cloth. Each shoe is taken from the garment as placed on the body
before any deformation, then fitted to its own foot as one rigid piece: turned to the foot's direction, uniformly scaled so the foot fits
inside (length and width, plus room), heel at the heel, sole on the floor. It is skinned like the foot it covers (foot / ball bones), so the
toes can still bend. Pure numpy/scipy; metres, Z up."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def foot_frame(body, side):
    """Foot of `side` ('l' or 'r'): its skin points (dominant bone foot_/ball_ of that side), direction (heel -> toe in XY), length, width, heel."""
    names = np.array(body.bones); dom = names[body.w_idx[:, 0]]
    m = np.array([d in ("foot_" + side, "ball_" + side) or d.startswith(("bigtoe", "indextoe", "middletoe", "ringtoe", "littletoe")) and d.endswith("_" + side) for d in dom])
    P = body.verts[m]
    xy = P[:, :2] - P[:, :2].mean(0); w, vec = np.linalg.eigh(xy.T @ xy); ax = vec[:, -1]
    ball = body.rest[body.bones.index("ball_" + side)][:2, 3]; foot = body.rest[body.bones.index("foot_" + side)][:2, 3]
    if np.dot(ball - foot, ax) < 0:
        ax = -ax
    t = xy @ ax; n = np.array([-ax[1], ax[0]]); s = xy @ n
    return {"pts": P, "axis": ax, "len": float(np.ptp(t)), "width": float(np.ptp(s)), "heel_t": float(t.min()), "center": P[:, :2].mean(0), "floor": float(P[:, 2].min())}


def split_shoes(V, F, collar_z):
    """Triangles of the garment that are shoe: every corner below collar_z (relative to the garment's lowest point)."""
    z0 = V[:, 2].min()
    return (V[F][:, :, 2] < z0 + collar_z).all(1)


def fit_shoe(SV, ff, room_len=0.025, room_w=0.012):
    """Rigid, uniform fit of one shoe (vertices SV) onto foot frame ff. Returns new vertices and the scale."""
    xy = SV[:, :2] - SV[:, :2].mean(0); w, vec = np.linalg.eigh(xy.T @ xy); ax = vec[:, -1]
    # toe direction: the shoe is taller at the heel/instep than at the toe tip
    t = xy @ ax; front = SV[t > np.percentile(t, 85)]; back = SV[t < np.percentile(t, 15)]
    if front[:, 2].max() > back[:, 2].max():
        ax = -ax; t = -t
    n = np.array([-ax[1], ax[0]]); s_ = xy @ n
    scale = max((ff["len"] + room_len) / np.ptp(t), (ff["width"] + room_w) / np.ptp(s_))
    ang = np.arctan2(ff["axis"][1], ff["axis"][0]) - np.arctan2(ax[1], ax[0]); c, s = np.cos(ang), np.sin(ang); R = np.array([[c, -s], [s, c]])
    P = SV.copy(); P[:, :2] = (xy @ R.T) * scale; P[:, 2] = (SV[:, 2] - SV[:, 2].min()) * scale
    # heel of the shoe a little behind the heel of the foot, centred across the foot, sole on the floor
    tt = P[:, :2] @ ff["axis"]; nn = np.array([-ff["axis"][1], ff["axis"][0]])
    fpts = ff["pts"][:, :2]; f_t = fpts @ ff["axis"]; f_n = fpts @ nn
    shift_t = (f_t.min() - room_len * 0.4) - tt.min(); shift_n = 0.5 * (f_n.min() + f_n.max()) - 0.5 * ((P[:, :2] @ nn).min() + (P[:, :2] @ nn).max())
    P[:, :2] += shift_t * ff["axis"] + shift_n * nn; P[:, 2] += ff["floor"] - 0.002
    return P, float(scale)


def foot_weights(P, body, k=6):
    """Weights of the nearest foot skin points (inverse distance over 4 neighbours), top k bones."""
    names = np.array(body.bones); dom = names[body.w_idx[:, 0]]
    m = np.array([d.startswith(("foot_", "ball_", "calf_")) or "toe" in d for d in dom]); idx = np.where(m)[0]
    d, j = cKDTree(body.verts[idx]).query(P, 4); w = 1 / (d + 1e-4); w /= w.sum(1, keepdims=True)
    WI = -np.ones((len(P), k), np.int32); WV = np.zeros((len(P), k), np.float32)
    for i in range(len(P)):
        acc = {}
        for jj, ww in zip(idx[j[i]], w[i]):
            for c in range(body.w_idx.shape[1]):
                b = body.w_idx[jj, c]
                if b >= 0 and body.w_val[jj, c] > 0: acc[b] = acc.get(b, 0) + ww * body.w_val[jj, c]
        top = sorted(acc.items(), key=lambda x: -x[1])[:k]; tot = sum(v for _, v in top) or 1
        for c, (b, v) in enumerate(top): WI[i, c] = b; WV[i, c] = v / tot
    return WI, WV
