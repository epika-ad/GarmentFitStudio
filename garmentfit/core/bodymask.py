"""Hidden body: which body triangles the fitted garment covers in every test pose, so they can be removed.

Skin that isn't there can't poke through the cloth. This is what a MetaHuman outfit's "Body Hidden Face Map Texture" does;
GarmentFit Studio makes that mask from the fit instead of by hand, and also writes a trimmed body FBX for any other rig.

Rules (kept conservative, because removed skin shows as empty space if the cloth ever opens over it):
- a body vertex may be hidden only if a ray along its skin normal hits the garment within `max_gap` in the rest pose AND in
  every test pose (arms up, arms forward, stride, sit);
- vertices within `margin` of any skin that stays visible are kept, so cuffs, collars and hems never show a raw edge;
- head, neck, face and hand skin is never hidden;
- a triangle is hidden only when all three corners are hidden.
"""
from __future__ import annotations

import numpy as np

NEVER_HIDE = ("head", "neck", "FACIAL", "hand", "thumb", "index", "middle", "ring", "pinky", "metacarpal", "wrist")


def hidden_faces(body, G, F, w_idx, w_val, poses=None, max_gap=0.25, margin=0.03, poke_depth=0.015, fill=0, log=print):
    """Returns (hidden_tri bool[len(body.faces)], info dict). G: garment rest verts (fit space), F: kept garment triangles."""
    import trimesh
    from scipy.spatial import cKDTree
    from garmentfit.core import qa
    poses = dict(rest={}, **(poses if poses is not None else qa.POSES))
    nb = len(body.verts)
    from garmentfit.core.weightrules import dominant
    dom = [body.bones[i] for i in dominant(body)]
    allowed = ~np.array([d.startswith(NEVER_HIDE) for d in dom])
    covered = allowed.copy()
    for pname, pose in poses.items():
        idx = np.where(covered)[0]
        if len(idx) == 0:
            break
        if (pose is not None and len(pose)) if isinstance(pose, np.ndarray) else pose:
            Dm = pose if isinstance(pose, np.ndarray) else qa.fk(body, pose)   # a recorded engine pose (uepose) or bone rotations
            B2 = qa.skin(Dm, body.verts, body.w_idx, body.w_val); G2 = qa.skin(Dm, G, w_idx, w_val)
        else:
            B2, G2 = body.verts, G
        BN = qa.mesh_normals(B2, body.faces)
        tm = trimesh.Trimesh(G2, F, process=False)
        org = B2[idx] + BN[idx] * 0.0005
        loc, ray, _ = tm.ray.intersects_location(org, BN[idx], multiple_hits=False)
        hit = np.zeros(len(idx), bool)
        if len(ray):
            d = np.linalg.norm(loc - org[ray], axis=1)
            hit[ray[d < max_gap]] = True
        # skin poking just through the cloth (cloth up to `poke_depth` under the skin) is covered too: hiding it is the fix
        miss = np.where(~hit)[0]
        if len(miss):
            loc2, ray2, _ = tm.ray.intersects_location(B2[idx[miss]] - BN[idx[miss]] * 0.0005, -BN[idx[miss]], multiple_hits=False)
            if len(ray2):
                d2 = np.linalg.norm(loc2 - B2[idx[miss[ray2]]], axis=1)
                hit[miss[ray2[d2 < poke_depth]]] = True
        covered[idx[~hit]] = False
        log("hidden body: %-12s %5d of %d skin points still covered" % (pname, int(covered.sum()), int(allowed.sum())))
    if fill:   # close islands of skin left visible inside the clothes (ray misses through gaps between layers)
        import scipy.sparse as sp
        E = np.vstack([body.faces[:, [0, 1]], body.faces[:, [1, 2]], body.faces[:, [2, 0]]])
        A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(nb, nb)).tocsr(); A = ((A + A.T) > 0).astype(np.float32)
        deg = np.asarray(A.sum(1)).ravel() + 1e-9
        for _ in range(fill):
            share = np.asarray(A @ covered.astype(np.float32)).ravel() / deg
            grow = allowed & ~covered & (share >= 0.5)
            if not grow.any():
                break
            covered |= grow
        log("hidden body: %d skin points after closing the islands" % int(covered.sum()))
    # safety margin: keep skin close to anything that stays visible
    vis = np.where(~covered)[0]
    if len(vis) and covered.any():
        d, _ = cKDTree(body.verts[vis]).query(body.verts[covered])
        cv = np.where(covered)[0]; covered[cv[d < margin]] = False
    hidden = covered[body.faces].all(1)
    info = dict(hidden_triangles=int(hidden.sum()), body_triangles=int(len(body.faces)),
                hidden_percent=round(float(100.0 * hidden.sum() / max(1, len(body.faces))), 1), margin_cm=margin * 100, poses=list(poses))
    log("hidden body: %d of %d body triangles hidden (%.1f%%), %.0f cm safety margin" % (
        info["hidden_triangles"], info["body_triangles"], info["hidden_percent"], margin * 100))
    return hidden, info


def write_mask_png(path, body, hidden, size=2048, dilate_px=2):
    """MetaHuman-style hidden face map in the body's UV layout: white = keep (visible skin), black = hidden.
    Plug it into the outfit's Body Hidden Face Map Texture. Uses the same UV convention as MetaHuman masks (v flipped)."""
    import cv2
    if body.uv is None:
        return None
    img = np.zeros((size, size), np.uint8)
    uv = body.uv[~hidden]
    pts = np.stack([(uv[..., 0] % 1.0) * size, (1.0 - (uv[..., 1] % 1.0)) * size], -1)
    pts = np.round(pts * 16).astype(np.int32)                   # 4 bits of sub-pixel precision
    cv2.fillPoly(img, list(pts), 255, lineType=cv2.LINE_8, shift=4)
    if dilate_px:
        img = cv2.dilate(img, np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8))
    cv2.imencode(".png", img)[1].tofile(path)
    return path


def visible_mask_vertices(body, hidden):
    """bool per body vertex: used by at least one visible triangle."""
    v = np.zeros(len(body.verts), bool); v[body.faces[~hidden].ravel()] = True
    return v


def hide_outside_in_pose(body, G, F, TI, TW, D, protect=None, near=0.04, tol=0.002, log=print):
    """12 Nov: body triangles with any vertex OUTSIDE the cloth in pose D (the real Unreal idle), within `near` of cloth.
    Outside = on the outer side of the nearest cloth point's normal (normals oriented away from the skin). `protect` (bool per face)
    is never returned (wrists, hands, head)."""
    import numpy as np
    from scipy.spatial import cKDTree
    from garmentfit.core import qa
    S = qa.skin(D, body.verts, body.w_idx, body.w_val); Gp = qa.skin(D, G, TI, TW)
    used = np.unique(F); n = np.zeros_like(Gp); fn = np.cross(Gp[F[:, 1]] - Gp[F[:, 0]], Gp[F[:, 2]] - Gp[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    # orient each cloth normal away from the skin of ITS OWN limb (a sleeve next to the hip was oriented against the hip skin and
    # the forearm poking through the sleeve back counted as inside, Dashi 12 Nov); skin is tested against cloth of its own limb
    from garmentfit.core.weightrules import dominant
    bn = np.array(body.bones)
    def grp(names):
        names = np.asarray(names).astype(str)
        g = np.zeros(len(names), np.int8)
        for k, s_ in ((1, "_l"), (2, "_r")):
            g[np.array([(x.startswith(("upperarm", "lowerarm", "hand", "index", "middle", "ring", "pinky", "thumb")) and x.endswith(s_)) for x in names])] = k
        return g
    gs = grp(bn[dominant(body)]); gc = grp(bn[TI[used, 0]])
    out_v = np.zeros(len(S), bool)
    for k in (0, 1, 2):
        sk = np.where(gs == k)[0]; ck = used[gc == k]
        if not len(sk) or not len(ck):
            continue
        _, js = cKDTree(S[sk]).query(Gp[ck]); flip = ((Gp[ck] - S[sk][js]) * n[ck]).sum(1) < 0; n[ck[flip]] *= -1
        d, j = cKDTree(Gp[ck]).query(S[sk]); g = ck[j]; out_v[sk] = (d < near) & (((S[sk] - Gp[g]) * n[g]).sum(1) > tol)
    hid = out_v[body.faces].any(1)
    if protect is not None:
        hid &= ~protect
    if log:
        log("hidden body: %d more triangles hidden where skin is outside the cloth in the Unreal idle" % hid.sum())
    return hid
