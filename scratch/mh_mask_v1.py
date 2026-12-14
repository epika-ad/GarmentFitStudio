"""hidden body for a MetaHuman wearing an outfit FBX (on its skeleton): covered skin in every pose + feet in shoes, never the hands/head/neck."""
import sys, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.io.fbx_write import write_skinned_garment
from garmentfit.core import bodymask
from garmentfit.pipeline import feet_under_shoes
if __name__ == "__main__":
    bodyf, outfits, outf = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
    b = worker.call("load_body", bodyf); bix = {n: i for i, n in enumerate(b.bones)}
    Gs, Fs, WIs, WVs, off = [], [], [], [], 0
    for f in outfits:
        g = worker.call("load_body", f); rm = np.array([bix.get(n, 0) for n in g.bones])
        Gs.append(g.verts); Fs.append(g.faces + off); WIs.append(np.where(g.w_idx >= 0, rm[np.maximum(g.w_idx, 0)], -1)); WVs.append(g.w_val); off += len(g.verts)
    hid, info = bodymask.hidden_faces(b, np.vstack(Gs), np.vstack(Fs), np.vstack(WIs), np.vstack(WVs), poke_depth=0.03, log=lambda *a: None)
    hid |= feet_under_shoes(b)
    import os
    ray = float(os.environ.get("MASK_RAY_CM", 0)) / 100
    if ray > 0:  # wide clothes (folk trousers, robes): hide any skin that has cloth straight over it within `ray`, never hands/head/neck/near wrists
        import trimesh
        from scipy.spatial import cKDTree as _T
        from garmentfit.core import qa as _qa
        tmc = trimesh.Trimesh(np.vstack(Gs), np.vstack(Fs), process=False)
        cen = b.verts[b.faces].mean(1); FN = _qa.mesh_normals(b.verts, b.faces)[b.faces].mean(1); FN /= np.linalg.norm(FN, axis=1, keepdims=True) + 1e-12
        FN = np.where(((cen - b.verts.mean(0)) * FN).sum(1)[:, None] < 0, -FN, FN)
        dom = np.array([b.bones[i] for i in b.w_idx[b.faces[:, 0], 0]])
        wr = [b.rest[b.bones.index(n)][:3, 3] for n in ("hand_l", "hand_r") if n in b.bones]
        near_wrist = np.min([np.linalg.norm(cen - w, axis=1) for w in wr], axis=0) < 0.12 if wr else np.zeros(len(cen), bool)
        bad = np.array([d.startswith(("hand", "head", "neck", "thumb", "index", "middle", "ring", "pinky", "FACIAL")) for d in dom]) | near_wrist
        cand = np.where(~hid & ~bad)[0]
        locs, ri, _ = tmc.ray.intersects_location(cen[cand] + FN[cand] * 0.0005, FN[cand], multiple_hits=False)
        dd = np.linalg.norm(locs - cen[cand][ri], axis=1); add = cand[ri[dd < ray]]
        hid[add] = True; print("ray: %d more triangles hidden under wide cloth (within %.0f cm)" % (len(add), 100 * ray))
    below = float(os.environ.get("MASK_BELOW_CM", 0)) / 100
    if below > 0:  # long robes over shoes: nothing of the body below this height is ever seen
        cz = b.verts[b.faces].mean(1)[:, 2]; add = (~hid) & (cz < b.verts[:, 2].min() + below); hid |= add; print("below %.0f cm: %d more triangles hidden" % (100 * below, add.sum()))
    grow = float(os.environ.get("MASK_GROW_CM", 0)) / 100
    if grow > 0:  # close seam gaps in the cloth: also hide skin next to hidden skin when cloth is right above it (never hands, head, neck or near the wrists)
        from scipy.spatial import cKDTree
        cen = b.verts[b.faces].mean(1); G = np.vstack(Gs); dcl, _ = cKDTree(G).query(cen)
        dom = np.array([b.bones[i] for i in b.w_idx[b.faces[:, 0], 0]])
        wr = [b.rest[b.bones.index(n)][:3, 3] for n in ("hand_l", "hand_r") if n in b.bones]
        near_wrist = np.min([np.linalg.norm(cen - w, axis=1) for w in wr], axis=0) < 0.12 if wr else np.zeros(len(cen), bool)
        bad = np.array([d.startswith(("hand", "head", "neck", "thumb", "index", "middle", "ring", "pinky", "FACIAL")) for d in dom]) | near_wrist
        dh, _ = cKDTree(cen[hid]).query(cen); add = (~hid) & (dh < grow) & (dcl < 0.015) & ~bad
        hid |= add; print("grown: %d more triangles hidden at seams" % add.sum())
    write_skinned_garment(outf, b, b.verts, b.faces[~hid], b.uv[~hid], b.mat[~hid], b.material_names, b.w_idx, b.w_val, mesh_name="SK_BodyHidden")
    print("hidden %d of %d body triangles -> %s" % (hid.sum(), len(hid), outf))
