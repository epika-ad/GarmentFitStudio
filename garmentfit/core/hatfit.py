"""Hat fitter: put a hat (qeleshe, fez, cap, women's hat, headscarf) on a head the way a hat is worn.

Rules (from the user: "hats must sit on the skull at the brow line, never squashed, weighted to the head, work with the hair"):
  - uniform scale only: the hat keeps its shape, it is only made the right size for the head;
  - it sits on the hat line: around the forehead at the front and lower over the back of the skull, never on the neck;
  - the skull (and the hair, when given) never comes through it: the hat is lifted along the head's up direction until clear;
  - it is skinned 100 % to the head bone.

Two ways to place it:
  transfer: the hat came on another head (a Character Creator model, a full Meshy character): keep exactly how it sat on that head
            (same height on the forehead, same tilt, same depth), mapped to the new head's hat line and size;
  seat:     the hat came alone (a Meshy/Tripo hat download): its rim goes on the new head's hat line, sized to the skull.

Everything is in metres, Z up (GarmentFit fit space). Pure numpy/scipy/trimesh, no Unreal or Blender."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


# ------------------------------------------------------------------------------------------------ head

def surface_points(V, F, n=80000, zmin=None, seed=0):
    """Area-weighted points on the triangles (low-poly heads have too few vertices to read the skull from)."""
    V = np.asarray(V, float); F = np.asarray(F)
    if zmin is not None:
        F = F[(V[F][:, :, 2] > zmin).any(1)]
    T = V[F]; A = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    rng = np.random.default_rng(seed); idx = rng.choice(len(F), n, p=A / A.sum())
    r1, r2 = rng.random(n), rng.random(n); s1 = np.sqrt(r1)
    P = T[idx, 0] * (1 - s1)[:, None] + T[idx, 1] * (s1 * (1 - r2))[:, None] + T[idx, 2] * (s1 * r2)[:, None]
    return np.vstack([V[V[:, 2] > (zmin if zmin is not None else -1e9)], P])


def head_frame(V: np.ndarray, front_hint: np.ndarray | None = None, hat_line=(0.090, 0.112), F=None) -> dict:
    """Hat-line frame of a head mesh (vertices of a head, or of a whole face/body mesh with the head on top).

    Returns centre (on the hat plane), up (plane normal), front, side, the skull contour's half sizes a (side) and b (front-back),
    top (crown height) and k (head size relative to a 15.5 cm wide head). hat_line = (front, back) depth below the crown in metres
    for a 15.5 cm head: the rim sits ~9 cm below the crown at the forehead and ~11 cm at the back of the skull."""
    V = np.asarray(V, float)
    top = V[:, 2].max()
    if F is not None:
        V = surface_points(V, F, zmin=top - 0.30)
    H = V[V[:, 2] > top - 0.30]
    cx = np.median(H[H[:, 2] > top - 0.05][:, 0])
    band = H[np.abs(H[:, 2] - (top - 0.08)) < 0.01]
    width = np.ptp(band[:, 0]) if len(band) > 10 else 0.155
    k = float(np.clip(width / 0.155, 0.7, 1.4))
    cy = 0.5 * (band[:, 1].min() + band[:, 1].max()) if len(band) > 10 else np.median(H[:, 1])
    # front: the nose is a sharp bump on the centre line; the back of the skull is round
    if front_hint is None:
        sl = H[(H[:, 2] < top - 0.11 * k) & (H[:, 2] > top - 0.17 * k)]
        mid = sl[np.abs(sl[:, 0] - cx) < 0.008]; sid = sl[(np.abs(sl[:, 0] - cx) > 0.03 * k) & (np.abs(sl[:, 0] - cx) < 0.05 * k)]
        if len(mid) > 3 and len(sid) > 3:
            dp = mid[:, 1].max() - sid[:, 1].max(); dm = sid[:, 1].min() - mid[:, 1].min()
            fy = 1.0 if dp > dm else -1.0
        else:
            fy = -1.0
        front = np.array([0.0, fy, 0.0])
    else:
        front = np.asarray(front_hint, float); front = front / np.linalg.norm(front)
    side = np.cross(front, [0, 0, 1.0]); side /= np.linalg.norm(side)
    zf, zb = top - hat_line[0] * k, top - hat_line[1] * k

    def extreme(z, sgn):  # the head surface point furthest along sgn*front at height z, on the centre line
        s = H[(np.abs(H[:, 2] - z) < 0.006) & (np.abs((H - [cx, 0, 0]) @ side) < 0.02)]
        if len(s) == 0:
            s = H[np.abs(H[:, 2] - z) < 0.012]
        p = s[np.argmax((s @ front) * sgn)]
        return p
    pf, pb = extreme(zf, +1), extreme(zb, -1)
    fwd = pf - pb; fwd /= np.linalg.norm(fwd)
    up = np.cross(side, fwd); up /= np.linalg.norm(up)
    if up[2] < 0:
        up = -up
    fwd = np.cross(up, side); fwd /= np.linalg.norm(fwd)   # exact orthonormal frame: a skewed frame would shear (squash) the hat
    side = np.cross(fwd, up); side /= np.linalg.norm(side)
    # skull contour on the plane through pf and pb with normal up
    d = (H - pf) @ up
    ring = H[(np.abs(d) < 0.005) & (H[:, 2] > zb - 0.06)]
    c0 = 0.5 * (pf + pb)
    if len(ring) > 20:
        rs, rf = (ring - c0) @ side, (ring - c0) @ fwd
        a = 0.5 * (np.percentile(rs, 99.5) - np.percentile(rs, 0.5)); cs = 0.5 * (np.percentile(rs, 99.5) + np.percentile(rs, 0.5))
        b = 0.5 * (rf.max() - rf.min()); cf = 0.5 * (rf.max() + rf.min())
        c0 = c0 + cs * side + cf * fwd
    else:
        a, b = 0.5 * width, 0.5 * np.linalg.norm(pf - pb)
    return {"center": c0, "up": up, "front": fwd, "side": side, "a": float(a), "b": float(b), "top": float(top), "k": k, "pf": pf, "pb": pb}


def _basis(F):
    return np.stack([F["side"], F["front"], F["up"]], 1)  # columns


# ------------------------------------------------------------------------------------------------- hat

def hat_frame(V: np.ndarray, up_hint=(0, 0, 1.0), front_hint=(0, -1.0, 0), rim_band=0.10) -> dict:
    """Rim frame of a hat on its own: the opening is the lowest band (rim_band of its height) along up_hint.
    Returns centre (rim centre), up, front, side, a, b (rim outer half sizes), height."""
    V = np.asarray(V, float); up = np.asarray(up_hint, float); up /= np.linalg.norm(up)
    h = V @ up; lo, hi = h.min(), h.max(); B = V[h < lo + rim_band * (hi - lo)]
    c = B.mean(0)
    # plane fit of the rim band
    u, s, vt = np.linalg.svd(B - c); n = vt[-1]
    if n @ up < 0:
        n = -n
    fr = np.asarray(front_hint, float); fr = fr - (fr @ n) * n; fr /= np.linalg.norm(fr)
    side = np.cross(fr, n); side /= np.linalg.norm(side)
    rs, rf = (B - c) @ side, (B - c) @ fr
    a, b = 0.5 * np.ptp(rs), 0.5 * np.ptp(rf); c = c + 0.5 * (rs.max() + rs.min()) * side + 0.5 * (rf.max() + rf.min()) * fr
    return {"center": c, "up": n, "front": fr, "side": side, "a": float(a), "b": float(b), "height": float(hi - lo)}


# ------------------------------------------------------------------------------------------------- fitting

def _apply(V, src_center, R, s, dst_center):
    return dst_center + s * (np.asarray(V, float) - src_center) @ R.T


def transfer(hat_V, src_head_V, dst_head_V, src_front=None, dst_front=None, src_F=None, dst_F=None):
    """Map a hat from the head it was made on to another head: same place on the hat line, same tilt and depth, uniform scale by the
    skull size (circumference ratio). Returns (verts, info)."""
    S, D = head_frame(src_head_V, src_front, F=src_F), head_frame(dst_head_V, dst_front, F=dst_F)
    R = _basis(D) @ _basis(S).T
    s = float(np.sqrt((D["a"] * D["b"]) / (S["a"] * S["b"])))
    info = {"mode": "transfer", "scale": s, "src": S, "dst": D, "map": (S["center"], R, s, D["center"])}
    return _apply(hat_V, S["center"], R, s, D["center"]), info


def settle_on_source(hat_V, hat_F, src_head_P, dst_head_P, info, hair_P=None, margin=0.002, hair_margin=0.002):
    """Transfer mode: the hat sat right on its source head, so the mapped source scalp is its inner surface (AI caps are often fused
    into their head and have no cavity of their own). Lift the hat along the new head's up direction by how far the new skull (and the
    hair) sticks out past that mapped scalp under the hat. Returns (verts, lift_m, points still out)."""
    import trimesh
    c_s, R, s, c_d = info["map"]; D = info["dst"]; up = D["up"]
    Sm = _apply(src_head_P, c_s, R, s, c_d)
    tm = trimesh.Trimesh(hat_V, hat_F, process=False)
    pts = [np.asarray(dst_head_P, float)]; marg = [np.full(len(dst_head_P), margin)]
    if hair_P is not None and len(hair_P):
        pts.append(np.asarray(hair_P, float)); marg.append(np.full(len(hair_P), hair_margin))
    P = np.vstack(pts); M = np.concatenate(marg)
    keep = ((P - D["center"]) @ up) > -0.01
    P, M = P[keep], M[keep]
    _, ray = tm.ray.intersects_id(P, np.tile(up, (len(P), 1)), multiple_hits=False)
    under = np.zeros(len(P), bool); under[ray] = True; P, M = P[under], M[under]
    ctr = Sm.mean(0); rP = np.linalg.norm(P - ctr, axis=1)
    _, j = cKDTree(Sm).query(P); rS = np.linalg.norm(Sm[j] - ctr, axis=1)
    excess = rP + M - rS                                 # > 0: the new head (or hair) is outside the old scalp there
    radial_up = np.clip(((P - ctr) / rP[:, None]) @ up, 0.3, 1.0)
    need = np.maximum(excess, 0) / radial_up             # lift along up that clears that much radial excess
    lift = float(np.percentile(need, 98)) if len(need) else 0.0
    return np.asarray(hat_V, float) + lift * up, lift, int((need > lift + 1e-4).sum())


def seat(hat_V, dst_head_V, margin=0.004, hat_up=(0, 0, 1.0), hat_front=(0, -1.0, 0), dst_front=None, thickness=0.004, dst_F=None):
    """Put a stand-alone hat on a head: its rim on the hat line, uniformly scaled so the inside of the rim (outer size minus the
    felt thickness) clears the skull by `margin` all round. Returns (verts, info)."""
    Hf, D = hat_frame(hat_V, hat_up, hat_front), head_frame(dst_head_V, dst_front, F=dst_F)
    s = max((D["a"] + margin) / max(Hf["a"] - thickness, 1e-3), (D["b"] + margin) / max(Hf["b"] - thickness, 1e-3))
    R = _basis(D) @ np.stack([Hf["side"], Hf["front"], Hf["up"]], 1).T
    return _apply(hat_V, Hf["center"], R, s, D["center"]), {"mode": "seat", "scale": float(s), "hat": Hf, "dst": D}


def _outside_hat(P, hat_V, hat_F, up=(0, 0, 1.0)):
    """True where a head/hair point is not safely under the hat. A ray from the point along `up` that meets the hat must first meet its
    underside (a face whose normal points back down); meeting an upward-facing face first means the point is inside the felt. A point
    with no hat above it but hat below it is coming out through the top. Points with no hat above or below are not under the hat.
    Works for hollow shells, open domes and solid (fused) AI caps alike."""
    import trimesh
    tm = trimesh.Trimesh(hat_V, hat_F, process=False); up = np.asarray(up, float)
    N = tm.face_normals.copy()
    if np.mean(np.sum((tm.triangles_center - tm.triangles_center.mean(0)) * N, 1) > 0) < 0.5:
        N = -N                                          # inward-wound mesh: flip
    bad = np.zeros(len(P), bool)
    # single-layer shell (one surface, no felt thickness) or thick shell / solid: count the layers above the rim centre
    h = (hat_V @ up); rim_c = hat_V[h < h.min() + 0.15 * np.ptp(h)].mean(0) + 0.01 * up
    _, r0 = tm.ray.intersects_id(rim_c[None], up[None], multiple_hits=True)
    single = len(r0) == 1
    tri, ray = tm.ray.intersects_id(P, np.tile(up, (len(P), 1)), multiple_hits=False)
    hit_up = np.zeros(len(P), bool); hit_up[ray] = True
    if not single:
        bad[ray] = (N[tri] @ up) > 0                     # thick felt: the first face above must be the underside
    rest = np.where(~hit_up)[0]
    if len(rest):
        tri2, ray2 = tm.ray.intersects_id(P[rest], np.tile(-up, (len(rest), 1)), multiple_hits=False)
        bad[rest[ray2]] = True
    return bad


def settle(hat_V, hat_F, head_V, frame, hair_P=None, margin=0.003, hair_margin=0.002, step=0.001, max_lift=0.06):
    """Lift the hat along the head's up direction until no scalp point above the rim (pushed out by `margin`) and no hair point
    (pushed out by `hair_margin`) is outside the hat shell inside its footprint. Returns (verts, lift_m, pokes_left)."""
    up, c = frame["up"], frame["center"]
    S = head_V[((head_V - c) @ up) > 0.003]
    ctr = S.mean(0); nS = S - ctr; nS /= np.linalg.norm(nS, axis=1, keepdims=True) + 1e-12
    pts = [S + nS * margin]
    if hair_P is not None and len(hair_P):
        Hh = np.asarray(hair_P, float); Hh = Hh[((Hh - c) @ up) > 0.0]
        nH = Hh - ctr; nH /= np.linalg.norm(nH, axis=1, keepdims=True) + 1e-12
        pts.append(Hh + nH * hair_margin)
    P = np.vstack(pts)
    lift = 0.0; V = np.asarray(hat_V, float)
    # only the points under the hat's crown footprint matter
    while True:
        bad = int(_outside_hat(P, V + lift * up, hat_F, up).sum())
        if bad <= max(2, int(0.002 * len(P))) or lift >= max_lift:
            return V + lift * up, lift, bad
        lift += step


def rim_gap(hat_V, hat_F, head_V, frame):
    """How far the lowest band of the hat stands off the head (median, 90th percentile, metres): a floating hat shows a big gap."""
    up, c = frame["up"], frame["center"]
    h = (hat_V - c) @ up; band = hat_V[h < h.min() + 0.012]
    d, _ = cKDTree(head_V).query(band)
    return float(np.median(d)), float(np.percentile(d, 90))


def head_weights(n, bones, head="head", k=6):
    """Skin weights: every hat vertex 100 % on the head bone."""
    bi = bones.index(head)
    w_idx = -np.ones((n, k), np.int32); w_val = np.zeros((n, k), np.float32)
    w_idx[:, 0] = bi; w_val[:, 0] = 1.0
    return w_idx, w_val
