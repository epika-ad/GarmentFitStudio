import sys, glob, numpy as np
sys.path.insert(0, ".")
from scipy.spatial import cKDTree
from garmentfit.io import worker
from garmentfit.core import qa
from garmentfit.pipeline import feet_under_shoes
if __name__ == "__main__":
    O = "C:/Users/user/Documents/CharacterFix/work/oldslim/"
    body = worker.call("load_body", O + "old_body.fbx"); bix = {n: i for i, n in enumerate(body.bones)}
    dom = np.array([body.bones[i] for i in body.w_idx[:, 0]])
    fore_v = np.array([d.startswith(("lowerarm", "upperarm")) for d in dom])
    pok = []
    for f in sorted(glob.glob(O + "newclothes/*_OldIsmail.fbx")):
        c = worker.call("load_body", f); WI = np.array([bix.get(b, 0) for b in c.bones])[c.w_idx]
        for pose in ({}, qa.POSES["arms_forward"], qa.POSES["arms_up"], qa.POSES["sit"]):
            Dm = qa.fk(body, pose); G2 = qa.skin(Dm, c.verts, WI, c.w_val); B2 = qa.skin(Dm, body.verts, body.w_idx, body.w_val); BN2 = qa.mesh_normals(B2, body.faces)
            dd, jj = cKDTree(B2).query(G2); bad = (dd < 0.05) & (np.sum((G2 - B2[jj]) * BN2[jj], 1) < -0.002) & fore_v[jj]
            pok += list(jj[bad])
    pu = np.unique(pok)
    hands = np.array([body.rest[bix["hand_l"]][:3, 3], body.rest[bix["hand_r"]][:3, 3]])
    dh = np.min(np.linalg.norm(body.verts[pu][:, None] - hands[None], axis=2), 1) if len(pu) else np.zeros(0)
    print("poke points by distance from the wrist joint (cm):", np.histogram(dh * 100, bins=[0, 5, 10, 15, 20, 25, 30, 60])[0].tolist())
    pok = list(pu[dh > 0.12])                       # never cut within 12 cm of the wrist: that's where a cut shows at the cuff
    near = np.zeros(len(body.verts), bool)
    if pok:
        d2, _ = cKDTree(body.verts[np.unique(pok)]).query(body.verts); near = d2 < 0.04
    hide = feet_under_shoes(body) | near[body.faces].any(1)
    print("arm skin through new sleeves at %d points; hiding %d triangles (feet %d, arm %d) of %d" % (len(np.unique(pok)), hide.sum(), feet_under_shoes(body).sum(), (near[body.faces].any(1) & ~feet_under_shoes(body)).sum(), len(hide)))
    uvc = body.uv.mean(1); ue = np.loadtxt(O + "old_body_tri_uv.txt")
    dd, j = cKDTree(np.c_[uvc[:, 0], 1 - uvc[:, 1]]).query(ue[:, 1:3]); print("uv match max %.1e" % dd.max())
    np.savetxt(O + "old_body_hide2_ue.txt", np.where(hide[j])[0], fmt="%d")
