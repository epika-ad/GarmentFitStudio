"""Tuck a character's neck skin under the collar (12 Nov 2026). The garment is never changed: wherever the MetaHuman FACE mesh's
neck skin lies outside the innermost collar layer below the collar's top edge, it is drawn toward the neck axis until it is
`gap` inside that layer. Full tuck up to `top - fade_cm`, none above the collar top, averaged over the skin so it stays smooth.
Works in fit space; the caller maps the moves back to the engine mesh (positions only, the rig is kept)."""
from __future__ import annotations

import numpy as np


def tuck(skin_V, G, F, neck_c, axis, gap=0.004, fade_cm=1.5, smooth_r=0.015, log=print):
    import trimesh
    from scipy.spatial import cKDTree
    ax = axis / np.linalg.norm(axis)
    d = skin_V - neck_c; h = d @ ax; radial = d - np.outer(h, ax); r = np.linalg.norm(radial, axis=1)
    dirs = radial / (r[:, None] + 1e-9)
    # cloth near the neck: collar top per angle (15 deg sectors)
    gd = G - neck_c; gh = gd @ ax; gr = np.linalg.norm(gd - np.outer(gh, ax), axis=1)
    ref = np.cross(ax, [1.0, 0, 0]); ref /= np.linalg.norm(ref); ref2 = np.cross(ax, ref)
    ang = lambda X: np.degrees(np.arctan2(X @ ref2, X @ ref))
    ga = ang(gd - np.outer(gh, ax)); sa = ang(radial)
    near = (gr < 0.11) & (gh > -0.05) & (gh < 0.16)
    top = np.full(len(skin_V), -np.inf)
    # 10 deg sectors; each sector's collar top is the highest of itself and its two neighbours on each side, so a gap or V notch in
    # the collar (Tripo shirts split at the centre back) is bridged and the skin in it is tucked like the skin beside it
    secs = np.arange(-180, 180, 10); tops = np.full(len(secs), -np.inf)
    for k, lo in enumerate(secs):
        mc = near & (ga >= lo) & (ga < lo + 10)
        if mc.sum() > 3: tops[k] = np.percentile(gh[mc], 98)
    tops2 = np.array([max(tops[(k + d) % len(secs)] for d in (-2, -1, 0, 1, 2)) for k in range(len(secs))])
    for k, lo in enumerate(secs):
        ms = (sa >= lo) & (sa < lo + 10); top[ms] = tops2[k]
    band = (r < 0.11) & (h > -0.06) & np.isfinite(top) & (h < top + 0.005)
    idx = np.where(band)[0]
    tm = trimesh.Trimesh(G, F, process=False)
    org = neck_c + np.outer(h[idx], ax)
    locs, ri, _ = tm.ray.intersects_location(org, dirs[idx], multiple_hits=True)
    r_in = np.full(len(idx), np.inf)
    if len(ri):
        dh = np.linalg.norm(locs - org[ri], axis=1)
        ok = dh > 0.015                                     # ignore cloth hits right at the axis (inner shells)
        np.minimum.at(r_in, ri[ok], dh[ok])
    fin = np.isfinite(r_in)
    if fin.any() and (~fin).any():   # no cloth along the ray (collar gap): depth of the nearest skin point that is under cloth
        _, jn = cKDTree(skin_V[idx][fin]).query(skin_V[idx][~fin]); r_in[~fin] = r_in[fin][jn] + (r[idx][~fin] - r[idx][fin][jn])
    import os as _os; _soft = bool(_os.environ.get("NECK_SOFT"))   # 13 Nov: open folk collars showed a pinched neck
    want = np.minimum(r[idx], np.maximum(r_in - gap, (0.88 if _soft else 0.6) * r[idx]))
    w = np.clip((top[idx] - h[idx]) / (fade_cm / 100), 0, 1); w = w * w * (3 - 2 * w)
    move = np.zeros_like(skin_V)
    move[idx] = -dirs[idx] * ((r[idx] - want) * w)[:, None]
    # smooth over the skin (no steps), but never let the smoothing push skin outward
    t = cKDTree(skin_V); nb = t.query_ball_point(skin_V[idx], smooth_r)
    sm = np.array([move[n].mean(0) for n in nb])
    move[idx] = np.where((np.linalg.norm(sm, axis=1) > np.linalg.norm(move[idx], axis=1))[:, None], sm, move[idx] * 0.5 + sm * 0.5)
    # the face mesh's lower flap (over the shoulders, chest and upper back) lies on the body under the clothes and pokes through
    # them: draw it in toward the neck axis and down, fading in below the neck base (the open front of a shirt keeps the body's
    # own chest skin, which the hidden-body mask leaves visible there)
    w2 = np.clip((-0.005 - h) / 0.035, 0, 1); w2 = w2 * w2 * (3 - 2 * w2)
    # the flap's wide part at the neck base (over the trapezius / shoulder blades) is far from the neck axis: tuck it as well
    w3 = np.clip((r - 0.085) / 0.025, 0, 1) * np.clip((0.03 - h) / 0.02, 0, 1); w3 = w3 * w3 * (3 - 2 * w3)
    w2 = np.maximum(w2, w3)
    # 12 Nov (O22 nape V): the flap pull may only act on skin already UNDER the collar (from 1 cm below the collar top), never on the
    # visible strip of neck between the hairline and the collar; skin far from the neck axis (shoulder flap) is always pulled
    wc = np.where(np.isfinite(top), np.clip((top - 0.01 - h) / 0.025, 0, 1), 1.0); wc = wc * wc * (3 - 2 * wc)
    wc = np.where(r > 0.10, 1.0, wc)
    w2 = w2 * wc
    flap = -dirs * (r * (0.2 if _soft else 0.55) * w2)[:, None] - np.outer((0.012 if _soft else 0.03) * w2, ax)
    bigger = np.linalg.norm(flap, axis=1) > np.linalg.norm(move, axis=1)
    move[bigger] = flap[bigger]
    moved = np.linalg.norm(move, axis=1)
    if log:
        log("neck tuck: %d skin points moved (max %.1f mm, mean %.1f mm of the moved)" % ((moved > 1e-4).sum(), 1000 * moved.max(), 1000 * moved[moved > 1e-4].mean() if (moved > 1e-4).any() else 0))
    return move
