import sys, numpy as np, cv2
sys.path.insert(0, ".")
from scipy.spatial import cKDTree
from garmentfit.io import worker
from garmentfit.core import bodymask
if __name__ == "__main__":
    D = "C:/Users/user/Documents/CharacterFix/work/oldslim/"
    body = worker.call("load_body", D + "old_body.fbx")
    Gs, Fs, WIs, WVs, off = [], [], [], [], 0
    bix = {n: i for i, n in enumerate(body.bones)}
    for n in ("coat", "shirt", "pants", "shoes"):
        c = worker.call("load_body", D + "clothes/" + n + ".fbx")
        keep = np.array([("Hide" not in c.material_names[k]) for k in c.mat]) if c.material_names else np.ones(len(c.faces), bool)
        remap = np.array([bix.get(b, 0) for b in c.bones])
        Gs.append(c.verts); Fs.append(c.faces[keep] + off); WIs.append(remap[c.w_idx]); WVs.append(c.w_val); off += len(c.verts)
        print(n, "verts", len(c.verts), "tris kept", keep.sum(), "of", len(c.faces), "bones matched", np.mean([b in bix for b in c.bones]).round(3))
    G = np.vstack(Gs); F = np.vstack(Fs); WI = np.vstack(WIs); WV = np.vstack(WVs)
    hidden, info = bodymask.hidden_faces(body, G, F, WI, WV, log=print)
    dom = np.array([body.bones[body.w_idx[f, 0]] for f in body.faces[:, 0]])
    import collections
    print("kept:", collections.Counter(d.split("_")[0] for d in dom[~hidden]).most_common(8))
    print("hidden:", collections.Counter(d.split("_")[0] for d in dom[hidden]).most_common(8))
    # compare with MileMask
    m = cv2.imdecode(np.fromfile("C:/Users/user/Downloads/transfer-01a1c291/MileMask.png", np.uint8), 0) / 255.0
    uvc = body.uv.mean(1); val = m[np.clip(((1 - uvc[:, 1] % 1) * m.shape[0]).astype(int), 0, m.shape[0] - 1), np.clip((uvc[:, 0] % 1 * m.shape[1]).astype(int), 0, m.shape[1] - 1)]
    mile_hidden = val < 0.5
    print("MileMask hides %d; ours hides %d; both %d; Mile hides but ours keeps %d" % (mile_hidden.sum(), hidden.sum(), (hidden & mile_hidden).sum(), (mile_hidden & ~hidden).sum()))
    # map to UE triangle order through UV centroids (UE v = 1 - FBX v)
    ue = np.loadtxt(D + "old_body_tri_uv.txt")
    key_f = np.c_[uvc[:, 0], 1 - uvc[:, 1]]
    dd, j = cKDTree(key_f).query(ue[:, 1:3])
    print("UV match distance max %.2e, median %.2e" % (dd.max(), np.median(dd)))
    ue_hidden = hidden[j]
    np.savetxt(D + "old_body_hide_ue.txt", np.where(ue_hidden)[0], fmt="%d")
    print("UE triangles to hide:", ue_hidden.sum())
