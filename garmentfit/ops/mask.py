"""Hidden body for a character wearing one or more outfit pieces (FBX on its skeleton): the skin covered in every test pose,
feet inside shoes, never the hands, head or neck. Writes a trimmed body FBX and a MetaHuman body mask PNG."""
from __future__ import annotations

import os

import numpy as np

NEVER = ("hand", "head", "neck", "thumb", "index", "middle", "ring", "pinky", "FACIAL")


def _protected(b, cen):
    dom = np.array([b.bones[i] for i in b.w_idx[b.faces[:, 0], 0]])
    wr = [b.rest[b.bones.index(n)][:3, 3] for n in ("hand_l", "hand_r") if n in b.bones]
    near_wrist = np.min([np.linalg.norm(cen - w, axis=1) for w in wr], axis=0) < 0.12 if wr else np.zeros(len(cen), bool)
    return np.array([d.startswith(NEVER) for d in dom]) | near_wrist


def hidden_body(body_path, outfit_paths, ray_cm=0.0, below_cm=0.0, grow_cm=0.0, poke_depth_cm=3.0, feet_in_shoes=True, log=print, progress=None, b=None):
    """Returns (body, hidden triangle mask, pieces [(V, F, WI, WV, piece)], info)."""
    from garmentfit.core import bodymask
    from garmentfit.io import worker
    from garmentfit.ops.checks import remap_weights
    from garmentfit.pipeline import feet_under_shoes
    step = progress or (lambda f, m: None)
    step(0.03, "Reading the body")
    b = b or worker.call("load_body", body_path)
    Gs, Fs, WIs, WVs, off, pieces = [], [], [], [], 0, []
    for k, f in enumerate(outfit_paths):
        step(0.08 + 0.15 * k / max(1, len(outfit_paths)), "Reading %s" % os.path.basename(f))
        g = worker.call("load_body", f)
        WI, WV, missing = remap_weights(g, b)
        if missing:
            log("%s: bones not in the body, ignored: %s" % (os.path.basename(f), ", ".join(missing[:8])))
        Gs.append(g.verts); Fs.append(g.faces + off); WIs.append(WI); WVs.append(WV); off += len(g.verts); pieces.append((g.verts, g.faces, WI, WV, g))
    step(0.25, "Finding the skin under the clothes in every pose")
    G, F = np.vstack(Gs), np.vstack(Fs)
    hid, info = bodymask.hidden_faces(b, G, F, np.vstack(WIs), np.vstack(WVs), poke_depth=poke_depth_cm / 100, log=log)
    if feet_in_shoes:
        hid |= feet_under_shoes(b)
    cen = b.verts[b.faces].mean(1)
    ray = float(ray_cm or 0) / 100
    if ray > 0:     # wide clothes (folk trousers, robes): hide any skin with cloth straight over it within `ray`
        step(0.70, "Wide clothes: skin with cloth straight over it")
        import trimesh
        from garmentfit.core import qa
        tmc = trimesh.Trimesh(G, F, process=False)
        FN = qa.mesh_normals(b.verts, b.faces)[b.faces].mean(1); FN /= np.linalg.norm(FN, axis=1, keepdims=True) + 1e-12
        FN = np.where(((cen - b.verts.mean(0)) * FN).sum(1)[:, None] < 0, -FN, FN)
        cand = np.where(~hid & ~_protected(b, cen))[0]
        locs, ri, _ = tmc.ray.intersects_location(cen[cand] + FN[cand] * 0.0005, FN[cand], multiple_hits=False)
        dd = np.linalg.norm(locs - cen[cand][ri], axis=1); add = cand[ri[dd < ray]]
        hid[add] = True; log("ray: %d more triangles hidden under wide cloth (within %.0f cm)" % (len(add), 100 * ray))
    below = float(below_cm or 0) / 100
    if below > 0:   # long robes over shoes: nothing of the body below this height is ever seen
        cz = cen[:, 2]; add = (~hid) & (cz < b.verts[:, 2].min() + below); hid |= add
        log("below %.0f cm: %d more triangles hidden" % (100 * below, add.sum()))
    grow = float(grow_cm or 0) / 100
    if grow > 0:    # close seam gaps in the cloth: also hide skin next to hidden skin when cloth is right above it
        step(0.85, "Closing seam gaps")
        from scipy.spatial import cKDTree
        dcl, _ = cKDTree(G).query(cen)
        dh, _ = cKDTree(cen[hid]).query(cen); add = (~hid) & (dh < grow) & (dcl < 0.015) & ~_protected(b, cen)
        hid |= add; log("grown: %d more triangles hidden at seams" % add.sum())
    info = dict(info, hidden_triangles=int(hid.sum()), hidden_percent=round(100.0 * hid.mean(), 1))
    log("hidden %d of %d body triangles (%.1f %%)" % (hid.sum(), len(hid), 100.0 * hid.mean()))
    return b, hid, pieces, info


def write_hidden(b, hid, out_fbx, mask_png=None, log=print):
    from garmentfit.core import bodymask
    from garmentfit.io.fbx_write import write_skinned_garment
    os.makedirs(os.path.dirname(os.path.abspath(out_fbx)), exist_ok=True)
    write_skinned_garment(out_fbx, b, b.verts, b.faces[~hid], b.uv[~hid], b.mat[~hid], b.material_names, b.w_idx, b.w_val, mesh_name="SK_BodyHidden")
    log("written %s" % out_fbx)
    if mask_png:
        if bodymask.write_mask_png(mask_png, b, hid):
            log("written %s" % mask_png)
        else:
            mask_png = None
    return out_fbx, mask_png
