"""GarmentFit Studio pipeline: garment + body in, fitted rigged FBX + textures + check renders + report out."""
from __future__ import annotations

import json
import os
import time
import traceback
from dataclasses import asdict, dataclass, field

import numpy as np

from garmentfit import __version__
from garmentfit.io import worker
from garmentfit.io.fbx_read import InputError

LANDMARKS = ("jaw", "neck", "shoulder", "chest", "waist", "hip", "thigh", "knee", "ankle", "floor")


@dataclass
class Options:
    garment_type: str = "auto"       # auto | suit | top | dress | trousers | coat | full_character
    cover: str = "auto"              # "top:bottom" from LANDMARKS, or auto
    triangles: int = 80000
    margin_mm: float = 9.0
    slim: float = 0.0                # 0 = auto
    sleeve_fit: bool = True
    sleeve_slim: float = 0.0         # 0 = auto
    keep_garment_shoes: bool = True
    shoes: str = "auto"              # auto | yes | no: override shoe detection
    legs: str = "auto"               # auto | yes | no: override trouser-leg detection
    hide_body: bool = True           # remove body skin the garment covers in every pose (trimmed body FBX + MetaHuman mask PNG)
    collar: str = "auto"             # auto | keep | push | lower
    neck_follow: float = 0.85
    texture_max: int = 4096
    flip_normal_green: bool = True
    speck_clean: bool = True
    auto_retry: bool = True
    arm_guard: bool = True           # only sleeves follow the arms (skirts / hems never take hand weights)
    ue_pose: str = ""                # optional: bone pose recorded in Unreal Play (grab_pose.py JSON), used by the collar check
    leg_rig: bool = False            # keep-shape: turn trouser legs onto the legs (sleeverig.rig_legs)
    sleeve_rig: bool = True          # keep-shape: turn sleeves onto the arms (off when the arms were already retargeted, scratch/tripo_repose.py)
    keep_shape: bool = False         # the garment keeps its exact shape: uniform scale + pose along the bones only; no pushes, slimming,
                                     # collar or shoe re-fit; the body under it is hidden instead (11 Nov: the user's rule for AI garments)
    tighten: bool = True             # take in oversized cloth per region (core/ease.py)
    perfect: bool = True             # humps, oversize, inflation, arm drag and idle-pose gates (core/fitgates.py)
    ease: str = "auto"               # ease table for the oversize gate: auto (garment type) | suit | coat | top | dress | folk | trousers
    renders: bool = True
    watermark: bool = False          # trial: "TRIAL" on every check render
    export: bool = True              # trial with no exports left: fit and check, but keep no files


@dataclass
class Result:
    ok: bool = False
    passed: int = 0
    total: int = 0
    gates: list = field(default_factory=list)
    fbx: str = ""
    textures: dict = field(default_factory=dict)
    renders: dict = field(default_factory=dict)
    report_html: str = ""
    options_used: dict = field(default_factory=dict)
    detected: dict = field(default_factory=dict)
    seconds: float = 0.0
    error: str = ""
    log: list = field(default_factory=list)


# ------------------------------------------------------------------------------------------------ garment analysis

def analyse(V, F, body):
    """Guess the garment type and coverage from its shape (before fitting). V in fit space, any scale."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    z0, z1 = V[:, 2].min(), V[:, 2].max(); H = z1 - z0
    W = np.ptp(V[:, 0])
    def slice_parts(fr, thick=0.02):
        z = z0 + fr * H
        m = np.abs(V[:, 2] - z) < thick * H
        idx = np.where(m)[0]
        if len(idx) < 30:
            return 0, 0.0
        # 2D clustering of the slice by x gaps
        xs = np.sort(V[idx, 0]); gaps = np.diff(xs)
        parts = 1 + int((gaps > 0.04 * H).sum())
        return parts, float(np.ptp(V[idx, 0]))
    def parts_fine(fr):
        z = z0 + fr * H; idx = np.where(np.abs(V[:, 2] - z) < 0.01 * H)[0]
        if len(idx) < 30:
            return 0, 0.0
        xs = np.sort(V[idx, 0]); return 1 + int((np.diff(xs) > 0.015 * H).sum()), float(np.ptp(xs))
    legs = sum((lambda pw: pw[0] == 2 and pw[1] < 0.4 * H)(parts_fine(f)) for f in (0.06, 0.10, 0.14, 0.18, 0.22)) >= 2   # two trouser legs (or legs under a short skirt)
    # a head on top (full character): a run of narrow, round slices down from the top
    head_z, run = None, 0
    for fr in np.arange(0.97, 0.70, -0.02):
        m = np.abs(V[:, 2] - (z0 + fr * H)) < 0.01 * H
        if m.sum() < 6:
            break
        w, dp = np.ptp(V[m, 0]), np.ptp(V[m, 1])
        if w <= 0.17 * H and dp >= 0.7 * w:
            run += 1; head_z = z0 + (fr - 0.01) * H
        else:
            break
    if run < 5:
        head_z = None
    p_mid, w_mid = slice_parts(0.12)
    ratio = H / max(W, 1e-6)
    widths = [slice_parts(f)[1] for f in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    upper_w = max(slice_parts(f)[1] for f in (0.6, 0.7, 0.8)) if H > 0 else 0
    torso_w = slice_parts(0.5)[1]
    sleeves = upper_w > 1.6 * max(torso_w, 1e-6)
    sleeves = sleeves or sum(parts_fine(f)[0] >= 3 for f in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7)) >= 2   # sleeves hanging down beside the body
    def depth(fr):
        z = z0 + fr * H; m = np.abs(V[:, 2] - z) < 0.02 * H
        return np.ptp(V[m, 1]) if m.sum() > 20 else 0.0
    shoes = legs and depth(0.02) > 1.4 * max(depth(0.15), 1e-6)
    if not legs:   # long skirt with the shoes peeking out under the hem: two narrow feet at the very bottom, far narrower than the hem
        pb, wb = parts_fine(0.015)
        hem = max(slice_parts(f)[1] for f in (0.08, 0.12, 0.16))
        shoes = pb == 2 and wb < 0.75 * hem
    accessory = ratio > 3.0 and max(widths) < 0.3 * H     # a tie, scarf or belt on its own
    if accessory:
        gtype = "accessory"
    elif legs:
        gtype = "suit" if sleeves or ratio > 1.3 else "trousers"
        if not sleeves and slice_parts(0.85)[1] < 1.2 * torso_w and ratio > 1.8:
            gtype = "trousers"
    elif ratio > 1.25 and w_mid > 0.9 * torso_w:
        gtype = "dress"
    else:
        gtype = "top"
    if head_z is not None and gtype != "accessory":
        gtype = "full_character"
    return dict(type=gtype, legs=bool(legs), sleeves=bool(sleeves), shoes=bool(shoes), aspect=round(float(ratio), 2),
                head_z=None if head_z is None else float(head_z))


def _mask_poses(opt, body):
    """hidden-body test poses for keep-shape fits: arms down, plus the idle recorded in Unreal when given"""
    from garmentfit.core import qa
    P = {"arms_down": qa.POSES["arms_down"]}
    if opt.ue_pose and os.path.isfile(opt.ue_pose):
        from garmentfit.core import uepose
        P["unreal_idle"] = uepose.load(opt.ue_pose, body)[0]
    return P



def smooth_weights_spatial(G, TI, TW, body, r, log=print):
    """14 Nov: every cloth point takes the distance-weighted mean skin weights of all cloth points within r metres (any layer, any
    material), so touching layers (tie on collar, shirt under jacket) and unwelded seams move together. Rigid shoe points keep theirs."""
    from scipy.spatial import cKDTree
    nb = len(body.bones); N, K = TI.shape
    feet = [i for i, n in enumerate(body.bones) if n.startswith(("foot_", "ball_")) or "toe" in n.lower()]
    W = np.zeros((N, nb), np.float32); np.add.at(W, (np.repeat(np.arange(N), K), TI.ravel()), TW.ravel())
    shoe = W[:, feet].sum(1) > 0.999
    src = np.where(~shoe)[0]; tree = cKDTree(G[src])
    out = W.copy(); moved = 0
    for i0 in range(0, len(src), 4000):
        idx = src[i0:i0 + 4000]; nbrs = tree.query_ball_point(G[idx], r)
        for i, nl in zip(idx, nbrs):
            if len(nl) < 2: continue
            j = src[np.asarray(nl)]; d = np.linalg.norm(G[j] - G[i], axis=1); w = np.exp(-2.0 * (d / r) ** 2)
            out[i] = (W[j] * w[:, None]).sum(0) / w.sum(); moved += 1
    TI2 = np.argsort(-out, axis=1)[:, :K]; TW2 = np.take_along_axis(out, TI2, 1); TW2 /= TW2.sum(1, keepdims=True) + 1e-12
    log("weights smoothed over %.1f cm: %d cloth points (shoes kept rigid: %d)" % (100 * r, moved, int(shoe.sum())))
    return TI2.astype(TI.dtype), TW2.astype(TW.dtype)



def hide_covered_layer(G, F, keep, mat, names, inner, rmax, log=print, zmax=None):
    """14 Nov: faces of the INNER materials (e.g. a shirt) that lie fully under other cloth: every corner sends 5 rays (outward normal
    and 4 tilts of 25 deg) and all of them hit another material's surface within rmax. Those faces can only ever poke through, so
    they are dropped. Open areas (shirt front between the lapels, collar, cuffs) see sky on some ray and stay."""
    import trimesh
    ids = [i for i, n in enumerate(names) if n in inner]
    if not ids:
        log("hide inner layer: none of %s in %s" % (inner, names)); return np.zeros(len(F), bool)
    inn = keep & np.isin(mat, ids); out = keep & ~np.isin(mat, ids)
    cover = trimesh.Trimesh(G, F[out], process=False)
    sub = trimesh.Trimesh(G, F[inn], process=False); vi = np.unique(F[inn]); N = sub.vertex_normals[vi]
    c = G[vi] - np.r_[np.median(G[:, 0]), np.median(G[:, 1]), 0] * np.array([1, 1, 0]); c[:, 2] = 0
    if ((N[:, :2] * c[:, :2]).sum(1) > 0).mean() < 0.5: N = -N          # face winding inward -> flip so rays go outward
    up = np.array([0, 0, 1.0]); sd = np.cross(N, up); sd /= np.linalg.norm(sd, axis=1, keepdims=True) + 1e-9; u2 = np.cross(sd, N)
    a = np.radians(25); cov = np.ones(len(vi), bool)
    for d in (N, N * np.cos(a) + sd * np.sin(a), N * np.cos(a) - sd * np.sin(a), N * np.cos(a) + u2 * np.sin(a), N * np.cos(a) - u2 * np.sin(a)):
        o = G[vi] + d * 0.0005; loc, ri, _ = cover.ray.intersects_location(o, d, multiple_hits=False)
        hit = np.full(len(vi), np.inf)
        if len(ri): np.minimum.at(hit, ri, np.linalg.norm(loc - o[ri], axis=1))
        cov &= hit < rmax
    cv = np.zeros(len(G), bool); cv[vi[cov]] = True
    drop = inn & cv[F].all(1)
    if zmax is not None: drop &= (G[F][:, :, 2] < zmax).all(1)        # never near the collar (the tie band showed)
    log("hide inner layer %s: %d of %d faces fully under other cloth dropped" % (",".join(inner), int(drop.sum()), int(inn.sum())))
    return drop



def collar_hug(G, skin, gap, sigma, log=print, cap=0.03):
    """14 Nov (user: neck looked pinched; approved widening the collar only): cloth around the neck that lies inside the neck skin (or
    closer than gap) moves straight out (radially from the neck axis) to skin + gap. The move fades out over the nearby cloth as a
    max-envelope of Gaussians (sigma), so the collar ring opens just enough and the rest of the garment keeps its shape."""
    from scipy.spatial import cKDTree
    t, r, a = skin.cyl(G); SK = skin.radius(t, a)
    top = t[(r < SK + 0.06)].max() if (r < SK + 0.06).any() else 0.0
    zone = (t > -0.015) & (t < top + 0.005) & (r < SK + gap)
    need = np.where(zone, np.clip(SK + gap - r, 0, cap), 0.0)
    hm = None
    if os.environ.get("HUG_MASK"):   # 15 Nov (crowd 04): only these points may move (the dark jacket collar); the white shirt collar
        hm = np.load(os.environ["HUG_MASK"])          # folded inside the neck stays hidden there (pushed out it lay flat around the
        if len(hm) != len(G): log("collar hug: HUG_MASK has %d points, garment %d - ignored" % (len(hm), len(G))); hm = None   # neck like a ring)
        else: need = np.where(hm, need, 0.0)
    src = np.where(need > 5e-4)[0]
    if not len(src):
        log("collar hug: nothing inside the neck"); return G
    rad = (G - skin.n1) - np.outer(t, skin.ax); rn = rad / np.maximum(np.linalg.norm(rad, axis=1), 1e-9)[:, None]
    tree = cKDTree(G[src]); f = np.zeros(len(G))
    for i, nl in enumerate(tree.query_ball_point(G, 4 * sigma)):
        if nl:
            d = np.linalg.norm(G[src[nl]] - G[i], axis=1); f[i] = (need[src[nl]] * np.exp(-0.5 * (d / sigma) ** 2)).max()
    f = np.maximum(f, need)
    if hm is not None: f = np.where(hm, f, 0.0)
    log("collar hug: %d cloth points were inside the neck (up to %.1f cm); %d points moved out, gap %.1f mm" % (len(src), 100 * need.max(), int((f > 5e-4).sum()), 1000 * gap))
    return G + rn * f[:, None]


def collar_center(G, F, keep, skin, log=print, zfade=0.09, rfade=None):
    """15 Nov (user: "the collar is way too sided ... I want the clothing to stay perfect" for many future animations): some AI outfits
    have their collar ring off the neck's centre in the NEUTRAL pose (crowd 04: jacket 2.1-2.3 cm, shirt 2.7-3.0 cm to his right). The
    collar area slides sideways by the offset measured at its own height (rings at 0, 2, 4 cm above neck_01: centre of the cloth within
    5 cm of the skin vs centre of the neck skin), fading out over zfade below the neck base and from rfade[0] to rfade[1] off the skin,
    so the rest of the garment stays where it is."""
    t, r, a = skin.cyl(G); gap = r - skin.radius(t, a)
    used = np.zeros(len(G), bool); used[F[keep].ravel()] = True
    fv = skin.mesh.vertices; fm = (skin.ft > 0.01) & (skin.ft < 0.05) & (skin.fr < 0.09)
    ncx = (np.percentile(fv[fm, 0], 2) + np.percentile(fv[fm, 0], 98)) / 2 if fm.sum() > 20 else skin.n1[0]
    tc, off = [], []
    for z0, z1 in ((-0.01, 0.01), (0.01, 0.03), (0.03, 0.05)):
        m = used & (t > z0) & (t < z1) & (gap < 0.05) & (gap > -0.04)
        if m.sum() >= 40:   # 16 Nov: a ring needs enough cloth (a few stray points 4 cm up read as a 6 cm offset on GN01)
            tc.append((z0 + z1) / 2); off.append((np.percentile(G[m, 0], 2) + np.percentile(G[m, 0], 98)) / 2 - ncx)
    if not tc:
        log("collar centre: no collar ring found"); return G
    off = [float(np.clip(x, -0.035, 0.035)) for x in off]   # never slide a collar more than 3.5 cm
    o = np.interp(t, tc, off)
    u = np.clip((t + 0.01 + zfade) / zfade, 0, 1); wt = u * u * (3 - 2 * u)
    if rfade is None:   # 1st try faded by distance from the skin: the collar's far side (5 cm off) moved less, ring got 2 cm wider
        rfade = tuple(float(x) for x in os.environ.get("COLLAR_CENTER_RFADE", "0.08,0.18").split(","))
    v = np.clip((gap - rfade[0]) / (rfade[1] - rfade[0]), 0, 1); wr = 1 - v * v * (3 - 2 * v)
    sh = -o * wt * wr
    log("collar centre: ring off the neck centre by %s cm (at %s cm above neck_01); %d points slid sideways (up to %.1f cm)" % (
        ", ".join("%+.1f" % (100 * x) for x in off), ", ".join("%.0f" % (100 * x) for x in tc), int((np.abs(sh) > 5e-4).sum()), 100 * np.abs(sh).max()))
    G2 = G.copy(); G2[:, 0] += sh; return G2


def collar_tip_fold(G, skin, t0, k, log=print, amin=30.0, amax=135.0, gmax=0.04, hug_gap=0.004, kr=1.0):
    """15 Nov (cape officials, user: fix what you see): after the collar hug the open shirt collar's two top corners stood out beside the
    jaw as white tips. Cloth at the sides of the neck (amin..amax degrees from the chin, within gmax of the skin) above t0 (m above
    neck_01) is pressed down along the neck axis: t -> t0 + (t - t0) * k. Soft edges in angle and distance, so no crease. The neck is
    wider lower down: a moved point that was outside the skin and now is inside (or nearer than hug_gap) goes straight out to skin +
    hug_gap. Cloth already hidden inside the neck stays there (a second full collar hug pulled those pieces out as a throat band)."""
    t, r, a = skin.cyl(G); gap = r - skin.radius(t, a)
    rel = np.abs(np.degrees((a - skin.chin + np.pi) % (2 * np.pi) - np.pi))
    ss = lambda e0, e1, x: np.clip((x - e0) / (e1 - e0), 0, 1) ** 2 * (3 - 2 * np.clip((x - e0) / (e1 - e0), 0, 1))
    w = ss(amin - 15, amin + 5, rel) * (1 - ss(amax - 5, amax + 15, rel)) * (1 - ss(gmax, gmax + 0.02, gap))
    dt = np.where(t > t0, (t0 + (t - t0) * k) - t, 0.0) * w
    mv = dt < -5e-4; n = int(mv.sum())
    G2 = G + np.outer(dt, skin.ax)
    if kr < 1:   # the corners also flare out (up to ~2.5 cm off the skin): bring that flare in toward the neck
        wr = w * ss(t0, t0 + 0.012, t) * (gap > hug_gap)
        rad = (G2 - skin.n1) - np.outer(t + dt, skin.ax); rad /= np.maximum(np.linalg.norm(rad, axis=1), 1e-9)[:, None]
        G2 -= rad * ((gap - hug_gap) * (1 - kr) * wr)[:, None]
        mv |= wr > 0.02
    t2, r2, a2 = skin.cyl(G2); SK2 = skin.radius(t2, a2)
    out = mv & (gap >= 0) & (r2 < SK2 + hug_gap)
    if out.any():
        rad = (G2[out] - skin.n1) - np.outer(t2[out], skin.ax); rad /= np.maximum(np.linalg.norm(rad, axis=1), 1e-9)[:, None]
        G2[out] += rad * (SK2[out] + hug_gap - r2[out])[:, None]
    log("collar tips: %d cloth points at the neck sides pressed down (up to %.1f cm) above %.1f cm; %d of them kept %.0f mm off the skin"
        % (n, -100 * dt.min() if n else 0, 100 * t0, int(out.sum()), 1000 * hug_gap))
    return G2


def collar_tip_cut(G, F, keep, skin, tcut, log=print, amin=5.0, aback=75.0, aend=100.0, top_back=0.07):
    """15 Nov (cape officials, user: fix what you see): the open shirt collar's top centimetre folds outward into two flaps that showed
    as white tips beside the jaw. Faces near the neck (-3..+8 cm from the skin) whose three points are all above the cut height are
    dropped. The cut height is tcut (m above neck_01) from amin to aback degrees off the chin, rising smoothly to top_back at aend, so
    the cape and the back of the collar are untouched. The kept points still above the cut (the new edge) go straight down onto the
    cut height, so the edge is a clean line, not a sawtooth. Returns (dropped faces, G)."""
    t, r, a = skin.cyl(G); gap = r - skin.radius(t, a)
    rel = np.abs(np.degrees((a - skin.chin + np.pi) % (2 * np.pi) - np.pi))
    u = np.clip((rel - aback) / (aend - aback), 0, 1); hc = tcut + (top_back - tcut) * u * u * (3 - 2 * u)
    zone = (rel > amin) & (rel < aend) & (gap > -0.03) & (gap < 0.08)
    p = zone & (t > hc)
    drop = keep & p[F].any(1)          # every triangle that reaches above the cut (snapping kept points down left slivers)
    used = np.zeros(len(G), bool); used[F[keep & ~drop].ravel()] = True
    edge = np.zeros(len(G), bool); edge[F[drop].ravel()] = True
    sn = used & edge & zone & (t < hc)  # the new edge: lifted onto the cut height, so it is one clean line
    G2 = G.copy(); G2[sn] += np.outer(hc[sn] - t[sn], skin.ax)
    log("collar tips: %d triangles of the collar's top flaps dropped (above %.1f cm at the front and sides), %d edge points lifted "
        "onto the cut (up to %.1f mm)" % (int(drop.sum()), 100 * tcut, int(sn.sum()), 1000 * float((hc[sn] - t[sn]).max()) if sn.any() else 0))
    return drop, G2


def collar_tip_shrink(G, F, keep, skin, tcut, s=0.15, log=print, amin=5.0, aback=75.0, aend=100.0, top_back=0.07):
    """15 Nov: same flaps as collar_tip_cut, but no cut (cutting through the folded flap left a ragged edge): every flap point (above
    the cut height, near the neck, at the front and sides) shrinks toward its nearest collar point at the cut height, to s of its
    distance. The flap becomes a lip a few mm high on the collar's top edge; the mesh stays whole, nothing else moves."""
    from scipy.spatial import cKDTree
    t, r, a = skin.cyl(G); gap = r - skin.radius(t, a)
    rel = np.abs(np.degrees((a - skin.chin + np.pi) % (2 * np.pi) - np.pi))
    u = np.clip((rel - aback) / (aend - aback), 0, 1); hc = tcut + (top_back - tcut) * u * u * (3 - 2 * u)
    used = np.zeros(len(G), bool); used[F[keep].ravel()] = True
    zone = used & (rel > amin) & (rel < aend) & (gap > -0.03) & (gap < 0.08)
    flap = zone & (t > hc); base = zone & (t <= hc) & (t > hc - 0.015)
    if not flap.any() or not base.any():
        log("collar tips: no flap found"); return G
    bi = np.where(base)[0]; d, j = cKDTree(G[bi]).query(G[flap]); B = G[bi[j]]
    G2 = G.copy(); G2[flap] = B + (G[flap] - B) * s
    # neighbouring flap points shrink toward different collar points -> small crumples: smooth the flap points only (edge points stay)
    E = np.vstack([F[keep][:, [0, 1]], F[keep][:, [1, 2]], F[keep][:, [2, 0]]]); E = np.vstack([E, E[:, ::-1]])
    E = E[flap[E[:, 0]]]
    for _ in range(int(os.environ.get("TIP_SMOOTH", "0"))):
        acc = np.zeros_like(G2); cnt = np.zeros(len(G2))
        np.add.at(acc, E[:, 0], G2[E[:, 1]]); np.add.at(cnt, E[:, 0], 1)
        m = flap & (cnt > 0); G2[m] = 0.5 * G2[m] + 0.5 * acc[m] / cnt[m][:, None]
    log("collar tips: %d flap points (above %.1f cm at the front and sides) shrunk to %.0f%% toward the collar edge (they reached %.1f cm "
        "from it, now %.1f mm)" % (int(flap.sum()), 100 * tcut, 100 * s, 100 * d.max(), 1000 * s * d.max()))
    return G2


def rigid_shoe_weights(body, G, TI, TW, log=print):
    """shoe points (below the ankle, near a foot) follow only that foot (the ball bone bends a shoe)"""
    bix = {n: i for i, n in enumerate(body.bones)}; TI = TI.copy(); TW = TW.copy(); n = 0
    for s in "lr":
        if "foot_" + s not in bix:
            continue
        fp = body.rest[bix["foot_" + s]][:3, 3]
        m = (G[:, 2] < fp[2] + 0.02) & (np.abs(G[:, 0] - fp[0]) < 0.10)
        TI[m] = -1; TW[m] = 0; TI[m, 0] = bix["foot_" + s]; TW[m, 0] = 1.0; n += int(m.sum())
    if log:
        log("shoes: %d points follow the foot rigidly (shape kept)" % n)
    return TI, TW


def default_cover(gtype, shoes):
    return {"suit": "jaw:floor" if shoes else "jaw:ankle", "full_character": "neck:floor",
            "dress": "neck:floor", "coat": "neck:auto", "top": "neck:auto", "trousers": "waist:floor" if shoes else "waist:ankle"}[gtype]


def landmark_heights(body):
    bix = {n: i for i, n in enumerate(body.bones)}
    H = {n: body.rest[bix[n]][:3, 3] for n in body.bones}
    g = lambda n: H[n][2] if n in H else None
    return {"jaw": g("head") - 0.03, "neck": g("neck_01") + 0.035, "shoulder": g("upperarm_l") + 0.04, "chest": g("spine_04"),
            "waist": g("spine_01") + 0.04, "hip": g("pelvis"), "thigh": (g("pelvis") + g("calf_l")) / 2, "knee": g("calf_l"),
            "ankle": g("foot_l") + 0.01, "floor": body.verts[:, 2].min()}


def feet_under_shoes(body):
    """body triangles of the feet (hidden inside the garment's own shoes)."""
    bix = {n: i for i, n in enumerate(body.bones)}
    fb = [i for n, i in bix.items() if n.startswith(("foot_", "ball_")) or "toe" in n.lower()]   # toes too: shoes are often short
    fdom = (np.isin(body.w_idx, fb) * body.w_val).sum(1)
    return (fdom[body.faces] > 0.5).all(1)


def check_body(body):
    need = ["pelvis", "spine_01", "spine_03", "spine_04", "spine_05", "neck_01", "head", "upperarm_l", "upperarm_r", "lowerarm_l",
            "lowerarm_r", "hand_l", "hand_r", "thigh_l", "thigh_r", "calf_l", "calf_r", "foot_l", "foot_r", "clavicle_l", "clavicle_r"]
    missing = [n for n in need if n not in body.bones]
    if missing:
        raise InputError("The body skeleton is missing these bones: %s. GarmentFit Studio needs a MetaHuman / UE5 Mannequin "
                         "style skeleton." % ", ".join(missing))


# ---------------------------------------------------------------------------------------------------------- run

def run(garment_path, body_path, out_dir, options: Options | None = None, face_path=None, name=None, log=print, progress=None, cancel=None):
    """Run the whole pipeline. Returns Result. Never raises for user-file problems (they end up in Result.error)."""
    from garmentfit.core import bodymask, cleanup, collar as collar_mod, decimate, qa, texture
    from garmentfit.core.fit import fit
    from garmentfit.io.fbx_write import write_skinned_garment

    opt = options or Options()
    T0 = time.time(); R = Result(); logs = R.log

    def say(msg):
        logs.append(msg); log(msg)

    def step(p, msg):
        say(msg)
        if progress:
            progress(p, msg)
        if cancel and cancel():
            raise InterruptedError("Cancelled")

    name = name or os.path.splitext(os.path.basename(garment_path))[0][:60].replace(" ", "_")
    try:
        os.makedirs(out_dir, exist_ok=True)
        step(0.02, "Reading the body")
        body = worker.call("load_body", body_path)
        check_body(body)
        step(0.08, "Reading the garment")
        g = worker.call("load_garment", garment_path)
        skin = None
        if face_path:
            step(0.12, "Reading the face (neck skin)")
            fv, ff = worker.call("load_face", face_path, body)
            bix = {n: i for i, n in enumerate(body.bones)}
            skin = collar_mod.NeckSkin(fv, ff, body.rest[bix["neck_01"]][:3, 3], body.rest[bix["head"]][:3, 3])
            if not skin.valid:
                say("The face mesh has no neck skin near neck_01; the collar step is skipped.")
                skin = None
        step(0.15, "Simplifying the garment")
        V, F, uv, mat = decimate.decimate(g.verts, g.faces, g.uv, g.mat, 10 ** 8 if opt.keep_shape else opt.triangles, log=say)
        det = analyse(V, F, body)
        if det.get("head_z") is not None:
            # full character: cut the head off at the neck; hands and bare skin are removed after the fit
            keep_t = V[F].mean(1)[:, 2] < det["head_z"]
            F = F[keep_t]; uv = uv[keep_t]; mat = mat[keep_t]
            used = np.unique(F); remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
            V = V[used]; F = remap[F]
            say("full character: head removed above the neck (%d triangles kept)" % len(F))
        if opt.shoes != "auto":
            det["shoes"] = opt.shoes == "yes"
        if opt.legs != "auto":
            det["legs"] = opt.legs == "yes"
        gtype = det["type"] if opt.garment_type == "auto" else opt.garment_type
        det["type_used"] = gtype
        if gtype == "accessory":
            raise InputError("This looks like an accessory on its own (a tie, scarf or belt). GarmentFit Studio 1.0 fits clothing that "
                             "wraps the body: shirts, suits, dresses, coats, trousers, folk costumes. Download the accessory together with "
                             "the outfit it belongs to, or choose a garment type by hand.")
        cover = default_cover(gtype, det["shoes"]) if opt.cover == "auto" else opt.cover
        det["cover"] = cover
        say("garment: %s (legs %s, sleeves %s, shoes %s) -> cover %s" % (gtype, det["legs"], det["sleeves"], det["shoes"], cover))
        R.detected = det

        base = dict(cover=cover, posefit="none", sleeve_align=bool(opt.sleeve_fit and det["sleeves"]), margin=opt.margin_mm / 1000.0,
                    slim=opt.slim or (0.92 if gtype in ("suit", "coat", "full_character") else 1.0),
                    sleeve_slim=opt.sleeve_slim or (0.85 if gtype == "dress" else 1.0), drop_feet=not opt.keep_garment_shoes)
        if opt.keep_shape:
            base = dict(cover=cover, posefit="none", sleeve_align=False, margin=opt.margin_mm / 1000.0, slim=float(os.environ.get("KEEP_SLIM", "1.0")), sleeve_slim=1.0,
                        drop_feet=False, nocollide=True, uniform=True)   # KEEP_SLIM (5 Dec): >1 widens width+depth (folk costumes looked small)   # the garment is never posed; sleeves are turned by sleeverig   # spine, collarbones and legs stay straight; arms fully posed
        variants = [base]
        if opt.auto_retry and not opt.keep_shape:
            variants += [dict(base, margin=base["margin"] + 0.003), dict(base, posefit="skeleton")]
        best = None
        land = landmark_heights(body)
        ct, cb = cover.split(":")
        span = (land.get(cb, land["hip"]), land[ct])
        for vi, vopt in enumerate(variants):
            if vi and time.time() - T0 > 120:
                say("no time left for another try (limit 300 s): keeping the best so far"); break
            step(0.2 + 0.4 * vi / len(variants), "Fitting (try %d of %d)" % (vi + 1, len(variants)))
            r = fit(body, V, F, log=say, **vopt)
            GR, TI, TW = r["garm_rest"], r["w_idx"], r["w_val"]
            keep = r["tri_keep"].copy()
            if cb == "auto":     # the hem is wherever the garment ends: check coverage down to 5 cm above it
                span = (float(np.percentile(r["garm_aligned"][:, 2], 2)) + 0.05, land[ct])
            def trace(tag, GR_):
                if os.environ.get("GF_TRACE"):
                    Fk_ = F[keep]; e_ = np.vstack([Fk_[:, [0, 1]], Fk_[:, [1, 2]], Fk_[:, [2, 0]]]); A_ = r["garm_aligned"]
                    rr = np.linalg.norm(GR_[e_[:, 0]] - GR_[e_[:, 1]], axis=1) / (np.linalg.norm(A_[e_[:, 0]] - A_[e_[:, 1]], axis=1) + 1e-9)
                    say("TRACE %-14s stretch %.2f%%  t=%.1fs" % (tag, 100 * np.mean(rr > 1.5), time.time() - T0))
            trace("fit", GR)
            if gtype == "full_character":
                keep &= ~cleanup.remove_character_skin(GR, F, TI, TW, body.bones, log=say)
            sl = cleanup.long_edges(GR, F) & (not opt.keep_shape)
            keep &= ~sl
            if sl.any():
                say("removed %d sliver triangles (edge > 12 cm)" % int(sl.sum()))
            cinfo = {}
            face_w = None
            if opt.keep_shape and det["sleeves"] and opt.sleeve_rig:
                from garmentfit.core.sleeverig import rig_sleeves
                GR, TI, TW, _ = rig_sleeves(GR, F[keep], TI, TW, body, log=say)
            if opt.keep_shape and opt.leg_rig and det["legs"]:
                from garmentfit.core.sleeverig import rig_legs
                GR, TI, TW, _ = rig_legs(GR, F[keep], TI, TW, body, log=say)
            if skin is not None and opt.keep_shape:
                # the collar moves exactly like the neck skin it wraps (the skin is in the MetaHuman face mesh)
                from garmentfit.core.weightrules import follow_skin, remap_to_body
                fb = worker.call("load_body", face_path)
                from garmentfit.core.weightrules import _sparse
                face_w = _sparse(remap_to_body(fb, body), 8) if len(fb.verts) == len(fv) else None
                if len(fb.verts) == len(fv):
                    bix = {n: i for i, n in enumerate(body.bones)}
                    TI, TW, nn = follow_skin(body, GR, F[keep], TI, TW, fv, remap_to_body(fb, body),
                                             zmin=body.rest[bix["clavicle_l"]][2, 3] - 0.02 if "clavicle_l" in bix else None, log=say)
                else:
                    say("collar: face mesh vertex counts differ (%d / %d), neck weights not copied" % (len(fb.verts), len(fv)))
            if skin is not None and not opt.keep_shape:
                GR, cinfo = collar_mod.fit_collar(GR, skin, mode=opt.collar if opt.collar != "push" else "ring", log=say)
                trace("collar", GR)
                if opt.neck_follow > 0:
                    bix = {n: i for i, n in enumerate(body.bones)}
                    TI, TW, nn = collar_mod.neck_follow_weights(GR, skin, TI, TW, bix["neck_01"], opt.neck_follow)
                    say("collar: %d points follow neck_01 (up to %d%%)" % (nn, 100 * opt.neck_follow))
            if opt.tighten and not opt.keep_shape:
                from garmentfit.core.ease import tighten_tubes
                uv0 = np.zeros(len(GR), bool); uv0[F[keep].ravel()] = True
                GR, _ = tighten_tubes(GR, F[keep], body, TI, TW, gtype=(gtype if opt.ease == "auto" else opt.ease), used=uv0, log=say)
                if (gtype if opt.ease == "auto" else opt.ease) in ("suit", "coat", "top", "full_character"):
                    from garmentfit.core.ease import tighten_shoulders
                    GR, _ = tighten_shoulders(GR, F[keep], body, used=uv0, log=say)
            if opt.arm_guard:
                from garmentfit.core.weightrules import arm_guard
                TI, TW, _ = arm_guard(body, GR, F[keep], TI, TW, log=say)
            if opt.keep_shape and det["shoes"]:
                TI, TW = rigid_shoe_weights(body, GR, TI, TW, log=say)
            if os.environ.get("COLLAR_WIDEN") and skin is not None and opt.keep_shape:   # 14 Nov (user approved): the heroes' collars
                GR, _cw = collar_mod.fit_collar(GR, skin, mode="push", log=say, max_push=float(os.environ["COLLAR_WIDEN"]),   # were up to ~2 cm
                                                skip_deg=float(os.environ.get("COLLAR_SKIP_DEG", "20")))           # narrower than the neck: widen ONLY the
                say("collar widened (ring only, fades out below): up to %.1f cm" % _cw.get("ring_push_max_cm", 0))  # collar ring, rest unchanged
            if os.environ.get("COLLAR_CENTER") and skin is not None and opt.keep_shape:   # 15 Nov: collar onto the neck's centre first
                GR = collar_center(GR, F, keep, skin, log=say)
            if os.environ.get("COLLAR_HUG") and skin is not None and opt.keep_shape:   # 14 Nov: precise version of the collar widening
                GR = collar_hug(GR, skin, float(os.environ["COLLAR_HUG"]), float(os.environ.get("COLLAR_HUG_SIGMA", "0.015")), log=say)
            if os.environ.get("COLLAR_TIP_SHRINK") and skin is not None and opt.keep_shape:   # 15 Nov: the open collar's top flaps
                GR = collar_tip_shrink(GR, F, keep, skin, float(os.environ["COLLAR_TIP_SHRINK"]), s=float(os.environ.get("COLLAR_TIP_S", "0.15")), log=say)   # showed as tips by the jaw
            if os.environ.get("WEIGHT_SMOOTH_R"):   # 14 Nov (Luigj's CC suit): layers and unwelded seams got different weights ->
                TI, TW = smooth_weights_spatial(GR, TI, TW, body, float(os.environ["WEIGHT_SMOOTH_R"]), log=say)   # back seam opened, tie cut the collar
            if opt.keep_garment_shoes and det["shoes"] and not opt.keep_shape:
                GR = cleanup.fit_shoes(GR, F, TI, TW, body, keep, log=say)
                trace("shoes", GR)
            used_v = np.zeros(len(GR), bool); used_v[F[keep].ravel()] = True
            if not opt.keep_shape:
                GR = cleanup.final_collide(GR, body, margin=vopt["margin"], keep_mask=used_v, log=say)
            if not opt.hide_body and not opt.keep_shape:   # with the body hidden, skin poking through a cloth face is removed instead (no stretch)
                GR = cleanup.body_poke_push(GR, F, keep, body, margin=vopt["margin"], z_span=span, log=say)
                GR = cleanup.final_collide(GR, body, margin=vopt["margin"], keep_mask=used_v, log=say)
            trace("poke", GR)
            if skin is not None and opt.collar != "keep" and not opt.keep_shape:
                GR, _ = collar_mod.fit_collar(GR, skin, mode="push", log=say, already=cinfo.get("ring_push"))   # the body push can nudge collar points back into the neck
                trace("collar2", GR)
            if skin is not None and opt.collar != "keep" and opt.neck_follow > 0 and not opt.keep_shape:
                for _ in range(2):
                    GR, pushed = collar_mod.pose_safe_push(GR, skin, body, TI, TW, qa.HEAD_POSES, log=say)
                    if pushed < 2e-4:
                        break
            trace("end", GR)
            n0 = keep.sum()
            if not opt.keep_shape:
                keep = cleanup.drop_stretched(GR, r["garm_aligned"], F, keep) & ~cleanup.long_edges(GR, F)
            if n0 - keep.sum():
                say("removed %d triangles stretched by the collar/collision steps" % int(n0 - keep.sum()))
            if os.environ.get("HIDE_INNER_MATS"):   # 14 Nov (Luigj): shirt flecks through the jacket at the back seams -> drop the
                _zmax = body.rest[body.bones.index("neck_01")][2, 3] - float(os.environ.get("HIDE_INNER_BELOW_NECK", "0.05"))   # collar + tie band stay
                keep = keep & ~hide_covered_layer(GR, F, keep, mat, list(g.material_names), os.environ["HIDE_INNER_MATS"].split(","),
                                                  float(os.environ.get("HIDE_INNER_R", "0.03")), log=say, zmax=_zmax)   # inner-layer faces fully under another layer
            Fk = F[keep]
            hidden, hinfo, visible = None, {}, None
            if opt.hide_body:
                hidden, hinfo = bodymask.hidden_faces(body, GR, Fk, TI, TW, log=say, **(dict(poke_depth=0.06, margin=0.02, fill=12, poses=_mask_poses(opt, body)) if opt.keep_shape else {}))
                if opt.keep_garment_shoes and det["shoes"]:
                    hidden |= feet_under_shoes(body)
                    # 12 Nov: heeled / short shoes on a flat MetaHuman foot: toes, heel and the ankle edge (half calf-weighted) show
                    # around the shoe. Hide every skin triangle below the top of that shoe; the leg above it stays.
                    bixf = {n: i for i, n in enumerate(body.bones)}; tc = body.verts[body.faces]
                    for s_ in "lr":
                        if "foot_" + s_ not in bixf:
                            continue
                        fp = body.rest[bixf["foot_" + s_]][:3, 3]
                        sm = (GR[:, 2] < fp[2] + 0.02) & (np.abs(GR[:, 0] - fp[0]) < 0.10) & used_v
                        if sm.sum() < 30:
                            continue
                        top = float(np.percentile(GR[sm, 2], 98))
                        side = np.abs(tc[:, :, 0].mean(1) - fp[0]) < 0.10
                        hidden |= side & (tc[:, :, 2].max(1) < top - 0.005)
                    hinfo["hidden_triangles"] = int(hidden.sum())
                if opt.keep_shape:
                    # 12 Nov (stage check of O10): a cut edge must lie where it is never seen.
                    #  - arms: forearm and hand skin is never cut (a cut across the forearm showed its jagged edge at the cuff in the idle);
                    #    the cut edge is then at the elbow, deep inside the sleeve
                    #  - trousers: all shin / ankle / foot skin below mid-calf is hidden (the cut at the shoe top showed behind the heel)
                    from garmentfit.core.weightrules import dominant
                    bn_ = np.array(body.bones)[dominant(body)].astype(str); bx_ = {n: i for i, n in enumerate(body.bones)}
                    fdom = bn_[body.faces]
                    fore = np.array([[b.startswith(("lowerarm", "hand", "index", "middle", "ring", "pinky", "thumb")) for b in row] for row in fdom]).all(1)
                    # never cut near the wrist (the cut edge would show at the cuff); higher up the forearm the mask may hide skin that
                    # pokes through the sleeve: with the sleeve centred on the arm that cut edge stays inside the sleeve
                    tcen = body.verts[body.faces].mean(1); nearw = np.zeros(len(tcen), bool)
                    for s_ in "lr":
                        if "hand_" + s_ in bx_:
                            nearw |= np.linalg.norm(tcen - body.rest[bx_["hand_" + s_]][:3, 3], axis=1) < 0.14
                    hidden &= ~(fore & nearw)
                    if os.environ.get("KEEP_FOREARM"):   # wide / open sleeves: the forearm is seen inside the sleeve, never cut it
                        hidden &= ~fore
                    nearw6 = np.zeros(len(tcen), bool)            # poke-through in the idle may still be hidden down to 6 cm above the wrist
                    for s_ in "lr":
                        if "hand_" + s_ in bx_:
                            nearw6 |= np.linalg.norm(tcen - body.rest[bx_["hand_" + s_]][:3, 3], axis=1) < 0.06
                    if opt.ue_pose and os.path.isfile(opt.ue_pose):
                        from garmentfit.core import uepose as _uep
                        # 12 Nov (Dashi): forearm skin 6+ cm above the wrist that has NO cloth outside it in the idle (ray from the arm
                        # axis) is hidden; that skin shows through a gap at the back of the sleeve, the cut edge stays inside the sleeve
                        import trimesh
                        Dp = _uep.load(opt.ue_pose, body)[0]; Sk = qa.skin(Dp, body.verts, body.w_idx, body.w_val); Gq = qa.skin(Dp, GR, TI, TW)
                        tmq = trimesh.Trimesh(Gq, Fk, process=False); more = np.zeros(len(body.verts), bool)
                        for s_ in "lr":
                            if "hand_" + s_ not in bx_:
                                continue
                            Wq = lambda n: (Dp[bx_[n]] @ np.r_[body.rest[bx_[n]][:3, 3], 1])[:3]
                            wr_, el_ = Wq("hand_" + s_), Wq("lowerarm_" + s_); ax_ = (el_ - wr_) / np.linalg.norm(el_ - wr_)
                            hh = (Sk - wr_) @ ax_; rv = (Sk - wr_) - np.outer(hh, ax_); rr_ = np.linalg.norm(rv, axis=1)
                            sel_ = np.where((hh > 0.06) & (hh < np.linalg.norm(el_ - wr_)) & (rr_ < 0.09) & (rr_ > 1e-4))[0]
                            if not len(sel_):
                                continue
                            org_ = wr_ + np.outer(hh[sel_], ax_); dr_ = rv[sel_] / rr_[sel_, None]
                            lq, rq_, _ = tmq.ray.intersects_location(org_, dr_, multiple_hits=True)
                            far_ = np.zeros(len(sel_)); np.maximum.at(far_, rq_, np.linalg.norm(lq - org_[rq_], axis=1))
                            more[sel_[far_ < rr_[sel_] + 0.001]] = True
                        hidden |= more[body.faces].any(1) & fore & ~nearw6
                        say("hidden body: %d forearm points with no sleeve outside them in the idle" % more.sum())
                        headish = np.array([[b.startswith(("head", "neck", "FACIAL")) for b in row] for row in fdom]).any(1)
                        if os.environ.get("SHOULDER_HIDE_R"):   # 13 Nov: neck-weighted skin is the real neck only near the neck axis;
                            _top = body.verts[body.verts[:, 2] > body.verts[:, 2].max() - 0.02].mean(0)   # the trapezius further out may hide
                            _fc = body.verts[body.faces].mean(1); _r = np.linalg.norm((_fc - _top)[:, :2], axis=1)
                            _hd = np.array([[b.startswith(("head", "FACIAL")) for b in row] for row in fdom]).any(1)
                            _n0 = headish.sum(); headish = _hd | (headish & (_r < float(os.environ["SHOULDER_HIDE_R"])))
                            say("shoulder skin: %d neck-weighted triangles beyond %.1f cm of the neck axis may hide if outside the cloth" % (_n0 - headish.sum(), 100 * float(os.environ["SHOULDER_HIDE_R"])))
                        handish = np.array([[b.startswith(("hand", "index", "middle", "ring", "pinky", "thumb")) for b in row] for row in fdom]).any(1)
                        hidden |= bodymask.hide_outside_in_pose(body, GR, Fk, TI, TW, _uep.load(opt.ue_pose, body)[0],
                                                                protect=(fore & nearw6) | headish | handish, log=say)
                    if os.environ.get("KEEP_FOREARM"):
                        hidden &= ~fore
                    if os.environ.get("BODY_TOP_HIDE"):   # 13 Nov: the safety strip of body skin round the neck base poked out over Tripo
                        _bt = body.verts[:, 2].max()       # collars in the idle as a flat beige plate; the face mesh's skirt covers it anyway
                        _tz = body.verts[body.faces][:, :, 2].min(1); _more = (_tz > _bt - float(os.environ["BODY_TOP_HIDE"])) & ~hidden
                        hidden |= _more; say("hidden body: %d triangles of the neck-base strip (face skirt covers them)" % _more.sum())
                    if os.environ.get("HIDE_FEET"):   # 13 Nov: Hoxha's toes poked out of the outfit's small slippers -> the shoes carry the feet
                        _fz = body.verts[body.faces][:, :, 2].max(1); _mf = (_fz < float(os.environ["HIDE_FEET"])) & ~hidden
                        hidden |= _mf; say("hidden body: %d foot triangles (the outfit's shoes replace the feet)" % _mf.sum())
                    if det["legs"] and "calf_l" in bx_ and not os.environ.get("BARE_FEET"):
                        tz = body.verts[body.faces][:, :, 2].max(1)
                        kz = body.rest[bx_["calf_l"]][2, 3]; az = body.rest[bx_["foot_l"]][2, 3]
                        hidden |= tz < (kz + az) / 2
                    hinfo["hidden_triangles"] = int(hidden.sum())
                visible = bodymask.visible_mask_vertices(body, hidden)
            gates = qa.run_gates(body, GR, Fk, TI, TW, r["garm_aligned"], span, skin_neck=skin, sleeves=det["sleeves"], legs=det["legs"],
                                 visible=visible)
            if opt.keep_shape and skin is not None and face_w is not None:
                # the collar check that matches what is seen: neck skin outside every cloth layer below the collar's top edge
                from garmentfit.core.fitgates import neck_outside_collar
                pz = {"rest": np.tile(np.eye(4), (len(body.bones), 1, 1))}; pz.update({k: qa.fk(body, v) for k, v in qa.HEAD_POSES.items()})
                if opt.ue_pose and os.path.isfile(opt.ue_pose):
                    from garmentfit.core import uepose
                    pz["unreal idle"] = uepose.load(opt.ue_pose, body)[0]
                nc = neck_outside_collar(body, GR, Fk, TI, TW, fv, face_w[0], face_w[1], pz)
                gates = [g_ for g_ in gates if g_["id"] != "G7"]
                for k_, (bad_, n_) in nc.items():
                    pc_ = 100.0 * bad_ / max(1, n_)
                    gates.append(dict(id="G7", name="Neck outside the collar, %s" % k_, value=round(pc_, 2), unit="% of collar-band neck points",
                                      limit="< 5", ok=bool(pc_ < 5.0)))
            if opt.perfect:
                from garmentfit.core.fitgates import perfect_gates
                uv_ = np.zeros(len(GR), bool); uv_[Fk.ravel()] = True
                gates += perfect_gates(body, GR, Fk, TI, TW, r["garm_aligned"], gtype=(gtype if opt.ease == "auto" else opt.ease), used=uv_,
                                       visible=visible, log=say)
            score = sum(gt["ok"] for gt in gates)
            say("try %d: %d of %d gates pass" % (vi + 1, score, len(gates)))
            cand = dict(r=r, GR=GR, TI=TI, TW=TW, keep=keep, gates=gates, score=score, opt=vopt, collar=cinfo, hidden=hidden, hidden_info=hinfo)
            if best is None or score > best["score"]:
                best = cand
            if score == len(gates):
                break
            # only a body-fit problem (G1-G6) is worth another fit; collar and weight gates don't change with these settings
            if all(gt["ok"] for gt in gates if gt["id"] in ("G1", "G2", "G3", "G4", "G5", "G6")):
                break
        R.options_used = dict(best["opt"], collar={k: v for k, v in best["collar"].items() if k != "ring_push"}, neck_follow=opt.neck_follow, triangles=opt.triangles)
        np.savez_compressed(os.path.join(out_dir, "debug_fit.npz"), GR=best["GR"], F=F, keep=best["keep"], TI=best["TI"], TW=best["TW"],
                            uv=uv, aligned=best["r"]["garm_aligned"], removed_by_fit=~best["r"]["tri_keep"],
                            mat=mat, material_names=np.array(g.material_names), body_path=np.array(str(body_path)))

        step(0.65, "Processing textures")
        tex_dir = os.path.join(out_dir, "textures")
        R.textures = texture.process_textures(g.textures, tex_dir, name, uv=uv[best["keep"]], max_size=opt.texture_max,
                                              flip_normal_green=opt.flip_normal_green, speck_clean=opt.speck_clean, log=say)
        step(0.72, "Writing the FBX")
        fbx = os.path.join(out_dir, name + ".fbx")
        keep = best["keep"]
        write_skinned_garment(fbx, body, best["GR"], F[keep], uv[keep], mat[keep], g.material_names, best["TI"], best["TW"],
                              textures=R.textures, mesh_name="SK_" + name)
        R.fbx = fbx
        hidden = best.get("hidden")
        if hidden is None and opt.keep_garment_shoes and det["shoes"]:
            hidden = feet_under_shoes(body)                     # hide_body off: still hide the feet inside the garment's shoes
        if hidden is not None and hidden.any():
            bf = os.path.join(out_dir, name + "_body_hidden.fbx")
            buv = body.uv if body.uv is not None else np.zeros((len(body.faces), 3, 2), np.float32)
            bmat = body.mat if body.mat is not None else np.zeros(len(body.faces), int)
            write_skinned_garment(bf, body, body.verts, body.faces[~hidden], buv[~hidden], bmat[~hidden], body.material_names or ["Body"],
                                  body.w_idx, body.w_val, mesh_name=(body.mesh_name or "Body") + "_Hidden")
            R.textures["body_hidden"] = bf
            say("body with the covered skin removed: %s (%d of %d triangles removed)" % (os.path.basename(bf), int(hidden.sum()), len(body.faces)))
            mp_ = bodymask.write_mask_png(os.path.join(out_dir, name + "_body_mask.png"), body, hidden)
            if mp_:
                R.textures["body_mask"] = mp_
                say("MetaHuman body hidden face map: %s (white = keep)" % os.path.basename(mp_))
            R.detected["hidden_body"] = best.get("hidden_info") or dict(hidden_triangles=int(hidden.sum()))
        step(0.78, "Checking the exported file")
        exp = export_check(fbx, body, best["GR"], F[keep])
        seconds = time.time() - T0
        R.gates = best["gates"] + [
            dict(id="G11", name="Exported FBX reads back identically", value=exp["max_diff_mm"], limit="< 1", unit="mm", ok=exp["ok"]),
            dict(id="G12", name="Run time", value=round(seconds, 1), limit="< 300", unit="s", ok=seconds < 300)]
        if opt.renders:
            step(0.82, "Rendering check images")
            R.renders = render_checks(out_dir, name, body, best, F, uv, g, skin, R.textures, watermark=opt.watermark)
        if not opt.export:
            import shutil
            for f_ in [R.fbx] + [v for v in R.textures.values()]:
                try:
                    os.remove(f_)
                except OSError:
                    pass
            shutil.rmtree(tex_dir, ignore_errors=True)
            R.fbx = ""; R.textures = {}
            say("Trial: no exports left, so the FBX and textures were not kept. Enter a licence key to export.")
        R.passed = sum(gt["ok"] for gt in R.gates); R.total = len(R.gates); R.ok = R.passed == R.total
        R.seconds = round(time.time() - T0, 1)
        step(0.97, "Writing the report")
        write_report(out_dir, name, R, garment_path, body_path, face_path)
        step(1.0, "Done: %d of %d gates pass" % (R.passed, R.total))
    except InterruptedError:
        R.error = "Cancelled."
    except InputError as e:
        R.error = str(e); say("ERROR: " + str(e))
    except Exception as e:  # pragma: no cover - reported to the user with the log
        R.error = "Unexpected error: %s" % e; say(traceback.format_exc())
    R.seconds = round(time.time() - T0, 1)
    with open(os.path.join(out_dir, "run.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(logs))
    return R


def export_check(fbx, body, GR, F):
    b2 = worker.call("load_body", fbx)
    used = np.unique(F)
    V = GR[used]
    ok_bones = all(n in body.bones for n in b2.bones)
    if len(b2.verts) != len(V):
        return dict(ok=False, max_diff_mm=999.0, note="vertex count %d vs %d" % (len(b2.verts), len(V)))
    d = float(np.abs(np.sort(b2.verts, 0) - np.sort(V, 0)).max()) * 1000
    return dict(ok=bool(ok_bones and d < 1.0), max_diff_mm=round(d, 4))


def render_checks(out_dir, name, body, best, F, uv, g, skin, textures, watermark=False):
    import cv2
    from garmentfit.core import qa
    from garmentfit.render.render import Renderer, sheet
    cdir = os.path.join(out_dir, "check"); os.makedirs(cdir, exist_ok=True)
    tex = None
    if textures.get("diffuse"):
        im = cv2.imdecode(np.fromfile(textures["diffuse"], np.uint8), cv2.IMREAD_COLOR)
        tex = cv2.cvtColor(cv2.resize(im, (2048, 2048), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    keep = best["keep"]; GR, TI, TW = best["GR"], best["TI"], best["TW"]
    out = {}

    def save(key, img):
        if watermark:
            h, w = img.shape[:2]
            ov = img.copy()
            for y in range(80, h, 220):
                cv2.putText(ov, "GarmentFit Studio TRIAL", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
            img = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
        p = os.path.join(cdir, "%s.png" % key)
        cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(p); out[key] = p

    R = get_renderer()
    R.clear_items()
    bfaces = body.faces
    if best.get("hidden") is not None:      # show the body the user will use with this garment
        bfaces = body.faces[~best["hidden"]]
    R.add(body.verts, bfaces); R.add(GR, F[keep], uv=uv[keep], image=tex)
    if skin is not None:
        R.add(skin.mesh.vertices, skin.mesh.faces)
    save("rest", sheet([R.shot(v) for v in ("front", "side", "back", "threequarter")], label="Rest pose"))
    if skin is not None:
        bix = {n: i for i, n in enumerate(body.bones)}
        n1 = body.rest[bix["neck_01"]][:3, 3]; c = n1 + skin.ax * 0.06
        save("neck", sheet([R.shot(v, center=c, half_h=0.14) for v in ("front_left", "front_right", "back")], label="Neck"))
    for pn in ("arms_forward", "sit"):
        Dm = qa.fk(body, qa.POSES[pn])
        R.clear_items()
        R.add(qa.skin(Dm, body.verts, body.w_idx, body.w_val), bfaces)
        R.add(qa.skin(Dm, GR, TI, TW), F[keep], uv=uv[keep], image=tex)
        save(pn, sheet([R.shot(v) for v in ("front", "threequarter")], label=pn.replace("_", " ").capitalize()))
    R.clear_items()
    return out


_RENDERER = None


def get_renderer():
    """One OpenGL context per process: a second standalone context leaves the first one's framebuffer unusable."""
    global _RENDERER
    if _RENDERER is None:
        from garmentfit.render.render import Renderer
        _RENDERER = Renderer((560, 840))
    return _RENDERER


def write_report(out_dir, name, R: Result, garment_path, body_path, face_path):
    rep = dict(app="GarmentFit Studio", version=__version__, name=name, garment=garment_path, body=body_path, face=face_path,
               ok=R.ok, passed=R.passed, total=R.total, seconds=R.seconds, gates=R.gates, detected=R.detected,
               options=R.options_used, fbx=R.fbx, textures=R.textures, renders=R.renders)
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, default=str)
    rows = "".join('<tr class="%s"><td>%s</td><td>%s</td><td>%.3g %s</td><td>%s</td><td>%s</td></tr>' % (
        "ok" if g_["ok"] else "bad", g_["id"], g_["name"], g_["value"], g_["unit"], g_["limit"], "pass" if g_["ok"] else "FAIL") for g_ in R.gates)
    imgs = "".join('<h3>%s</h3><img src="%s">' % (k.replace("_", " ").capitalize(), os.path.relpath(v, out_dir).replace("\\", "/")) for k, v in R.renders.items())
    html = """<!doctype html><meta charset="utf-8"><title>GarmentFit report: %s</title>
<style>body{font:14px system-ui,sans-serif;margin:24px;background:#16181c;color:#e6e6e6}table{border-collapse:collapse}
td{padding:4px 10px;border-bottom:1px solid #333}.ok td:last-child{color:#5fd27a}.bad td:last-child{color:#ff6b6b;font-weight:600}
img{max-width:100%%;border-radius:6px;margin:6px 0}h1{font-size:20px}</style>
<h1>%s: %d of %d quality gates pass (%.0f s)</h1><p>Detected: %s<br>Options: %s</p>
<table><tr><th>Gate</th><th>Check</th><th>Value</th><th>Limit</th><th></th></tr>%s</table>%s""" % (
        name, name, R.passed, R.total, R.seconds, json.dumps(R.detected), json.dumps(R.options_used, default=str), rows, imgs)
    p = os.path.join(out_dir, "report.html")
    with open(p, "w", encoding="utf-8") as f:
        f.write(html)
    R.report_html = p
