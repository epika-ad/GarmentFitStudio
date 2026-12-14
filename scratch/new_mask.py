import sys, glob, os, collections, numpy as np, cv2
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.core import bodymask
if __name__ == "__main__":
    D = sys.argv[1]; bodyf = sys.argv[2]; clothes = sys.argv[3].split(",")
    body = worker.call("load_body", bodyf); bix = {n: i for i, n in enumerate(body.bones)}
    Gs, Fs, WIs, WVs, off = [], [], [], [], 0
    for f in clothes:
        c = worker.call("load_body", f)
        keep = np.array([("Hide" not in c.material_names[k]) for k in c.mat]) if c.material_names else np.ones(len(c.faces), bool)
        remap = np.array([bix.get(b, 0) for b in c.bones])
        Gs.append(c.verts); Fs.append(c.faces[keep] + off); WIs.append(remap[c.w_idx]); WVs.append(c.w_val); off += len(c.verts)
        print(os.path.basename(f), "tris", keep.sum())
    hidden, info = bodymask.hidden_faces(body, np.vstack(Gs), np.vstack(Fs), np.vstack(WIs), np.vstack(WVs), log=print)
    from garmentfit.pipeline import feet_under_shoes
    hidden |= feet_under_shoes(body)
    dom = np.array([body.bones[body.w_idx[f, 0]] for f in body.faces[:, 0]])
    print("kept:", collections.Counter(d.split("_")[0] for d in dom[~hidden]).most_common(14)); print("hidden:", collections.Counter(d.split("_")[0] for d in dom[hidden]).most_common(10))
    m = cv2.imdecode(np.fromfile("C:/Users/user/Downloads/transfer-01a1c291/MileMask.png", np.uint8), 0) / 255.0
    uvc = body.uv.mean(1); val = m[np.clip(((1 - uvc[:, 1] % 1) * m.shape[0]).astype(int), 0, m.shape[0] - 1), np.clip((uvc[:, 0] % 1 * m.shape[1]).astype(int), 0, m.shape[1] - 1)]
    mile_keep = val >= 0.5
    arm = np.array([d.startswith(("lowerarm", "wrist", "hand", "thumb", "index_", "middle_", "ring_", "pinky")) for d in dom])
    from scipy.spatial import cKDTree
    from garmentfit.core import qa
    G_all, WI_all, WV_all = np.vstack(Gs), np.vstack(WIs), np.vstack(WVs)
    fore_v = np.array([d.startswith("lowerarm") for d in [body.bones[i] for i in body.w_idx[:, 0]]])
    pokers = []
    for pose in ({}, qa.POSES["arms_forward"], qa.POSES["arms_up"]):
        Dm = qa.fk(body, pose); G2 = qa.skin(Dm, G_all, WI_all, WV_all); B2 = qa.skin(Dm, body.verts, body.w_idx, body.w_val); BN2 = qa.mesh_normals(B2, body.faces)
        dd, jj = cKDTree(B2).query(G2); bad = (dd < 0.05) & (np.sum((G2 - B2[jj]) * BN2[jj], 1) < -0.002) & fore_v[jj]
        pokers += list(jj[bad])
    near = np.zeros(len(body.verts), bool)
    if pokers:
        d2, _ = cKDTree(body.verts[np.unique(pokers)]).query(body.verts); near = d2 < 0.04
    fore_t = np.array([d.startswith(("lowerarm", "wrist")) for d in dom]) & ~near[body.faces].any(1)
    keep_final = mile_keep | fore_t | (~hidden & arm)
    print("forearm skin poking through sleeves at %d points; hiding forearm within 4 cm of them" % len(np.unique(pokers)))
    print("MileMask keeps %d; adding %d forearm/wrist triangles from the clothes check; final keeps %d" % (mile_keep.sum(), (keep_final & ~mile_keep).sum(), keep_final.sum()))
    hidden = ~keep_final
    bodymask.write_mask_png(D + "keep_mask.png", body, hidden, size=2048, dilate_px=1)
    print("mask written", hidden.sum(), "hidden of", len(hidden))
