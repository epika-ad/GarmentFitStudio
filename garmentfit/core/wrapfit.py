"""Head wraps / turbans / headscarves that enclose the head (12 Nov 2026). The wrap keeps its exact shape: one uniform scale
and a position are searched so its inside sits snug around the skull (target gap ~1 cm) with no head point outside it, except
the face opening at the front. Hair under the wrap is hidden by the caller (it would poke through any real wrap)."""
from __future__ import annotations

import numpy as np


def ray_gaps(Gv, Gf, head, centre):
    """per head point: distance from the point outward (from `centre`) to the first wrap surface beyond it; inf = none"""
    import trimesh
    d = head - centre; r = np.linalg.norm(d, axis=1); u = d / r[:, None]
    locs, ri, _ = trimesh.Trimesh(Gv, Gf, process=False).ray.intersects_location(np.repeat(centre[None], len(head), 0), u, multiple_hits=True)
    gap = np.full(len(head), np.inf)
    if len(ri):
        dh = np.linalg.norm(locs - centre, axis=1) - r[ri]; ok = dh > 0; np.minimum.at(gap, ri[ok], dh[ok])
    return gap


def fit_wrap(V, Fc, face_V, head_joint, front=np.array([0, -1.0, 0]), target_gap=0.010, log=print, poke_w=0.5):
    POKE_W = poke_w   # 12 Nov: uncovered head points cannot be tucked under the wrap and show as skin patches (was 0.5)
    from scipy.optimize import minimize
    centre = head_joint + np.array([0, 0, 0.06])
    hz = face_V[:, 2]
    head = face_V[(hz > head_joint[2] - 0.05)]
    rel = head - centre
    # the face opening: in front of the head centre, from the chin to the brow, within the cheekbones
    opening = (rel @ front > 0.02) & (rel[:, 2] < 0.07) & (rel[:, 2] > -0.12) & (np.abs(rel[:, 0]) < 0.075)
    head = head[::max(1, len(head) // 1500)]; opening = opening[::max(1, len(opening) // 1500)]
    Vc = V - np.r_[V[:, :2].mean(0), V[:, 2].min()]
    def place(x):
        s, tx, ty, tz = x; return Vc * s + np.array([tx, ty, tz])
    def cost(x):
        g = ray_gaps(place(x), Fc, head, centre)
        cov = ~opening
        poke = np.isinf(g[cov]).mean()
        loose = np.clip(g[cov][np.isfinite(g[cov])] - target_gap, 0, None).mean() if np.isfinite(g[cov]).any() else 1
        tight = np.clip(0.004 - g[cov][np.isfinite(g[cov])], 0, None).mean() if np.isfinite(g[cov]).any() else 0
        face_cov = np.isfinite(g[opening]).mean() if opening.any() else 0       # don't cover the face
        return loose + 3 * tight + POKE_W * poke + 0.05 * face_cov
    top = face_V[:, 2].max()
    best = None
    for s in (0.34, 0.38, 0.42, 0.46):
        x0 = np.array([s, centre[0], centre[1], top + 0.03 - s * np.ptp(V[:, 2])])
        r = minimize(cost, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-5, maxiter=300))
        if best is None or r.fun < best.fun:
            best = r
    G = place(best.x); g = ray_gaps(G, Fc, head, centre); cov = ~opening
    info = dict(scale=round(float(best.x[0]), 4), height_cm=round(100 * float(np.ptp(G[:, 2])), 1),
                head_points_outside_pct=round(100 * float(np.isinf(g[cov]).mean()), 2),
                gap_median_mm=round(1000 * float(np.median(g[cov][np.isfinite(g[cov])])), 1),
                face_covered_pct=round(100 * float(np.isfinite(g[opening]).mean()), 1))
    if log:
        log("wrap: %s" % info)
    return G, info


def fit_cap(V, Fc, face_V, head_joint, rim_above_joint=0.072, target_gap=0.004, log=print):
    """Caps (qeleshe, fez, kapica): one uniform scale and a position so the skull above the hat line is inside the cap with a few
    mm of room and the cap's rim sits on the hat line; the cap keeps its exact shape."""
    from scipy.optimize import minimize
    centre = head_joint + np.array([0, 0, 0.06]); z_rim = head_joint[2] + rim_above_joint
    skull = face_V[face_V[:, 2] > z_rim + 0.005]; skull = skull[::max(1, len(skull) // 1200)]
    Vc = V - np.r_[V[:, :2].mean(0), V[:, 2].min()]
    def place(x):
        s, tx, ty, tz = x; return Vc * s + np.array([tx, ty, tz])
    def cost(x):
        G = place(x); g = ray_gaps(G, Fc, skull, centre); fin = np.isfinite(g)
        poke = 1 - fin.mean()
        loose = np.clip(g[fin] - target_gap, 0, None).mean() if fin.any() else 1
        tight = np.clip(0.002 - g[fin], 0, None).mean() if fin.any() else 0
        rim = abs(G[:, 2].min() - z_rim)
        # never over the eyes: face points between the brows and the rim must not be covered
        eyes = np.isfinite(ray_gaps(G, Fc, brow, centre)).mean() if len(brow) else 0
        sdev = max(0.0, abs(x[0] / s_ref - 1) - 0.12)
        return loose + 4 * tight + 0.6 * poke + 0.5 * rim + 0.5 * eyes + 2 * sdev
    best = None; top = face_V[:, 2].max()
    rel = face_V - centre
    brow = face_V[(rel[:, 1] < -0.03) & (face_V[:, 2] < z_rim - 0.005) & (face_V[:, 2] > z_rim - 0.05) & (np.abs(rel[:, 0]) < 0.06)]
    band = face_V[np.abs(face_V[:, 2] - (z_rim + 0.01)) < 0.01]
    vb = V[V[:, 2] < V[:, 2].min() + 0.25 * np.ptp(V[:, 2])]          # the cap's rim part
    s_ref = (np.ptp(band[:, 0]) + 0.012) / max(np.ptp(vb[:, 0]), 1e-6)    # rim as wide as the head at the hat line + 6 mm a side
    for f in (0.95, 1.0, 1.05):
        s0 = f * s_ref
        x0 = np.array([s0, skull[:, 0].mean(), skull[:, 1].mean(), z_rim])
        r = minimize(cost, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=400))
        if best is None or r.fun < best.fun:
            best = r
    G = place(best.x); g = ray_gaps(G, Fc, skull, centre); fin = np.isfinite(g)
    info = dict(scale=round(float(best.x[0]), 4), rim_cm_above_joint=round(100 * float(G[:, 2].min() - head_joint[2]), 1),
                skull_outside_pct=round(100 * float(1 - fin.mean()), 2), gap_median_mm=round(1000 * float(np.median(g[fin])), 1) if fin.any() else None,
                height_cm=round(100 * float(np.ptp(G[:, 2])), 1))
    if log:
        log("cap: %s" % info)
    return G, info
