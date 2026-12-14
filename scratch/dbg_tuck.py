import sys, json, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.core import uepose
    body = worker.call("load_body", Library().files("Officials (O06)")["body"])
    J = json.load(open("output/pilot/o10_pose.json")); ref_l = J["ref_local"]; ref = {}
    def comp(n):
        if n in ref: return ref[n]
        M = uepose._m(ref_l[n]["t"]); p = ref_l[n]["parent"]; ref[n] = (comp(p) @ M) if p in ref_l else M; return ref[n]
    names = [n for n in body.bones if n in ref_l]; [comp(n) for n in names]
    s, R, t = uepose._umeyama(np.array([ref[n][:3, 3] for n in names]), np.array([body.rest[body.bones.index(n)][:3, 3] for n in names]))
    L0 = np.array(json.load(open("output/pilot/o10_face.json"))["lods"][0]); V0 = L0 @ (s * R).T + t
    bix = {n: i for i, n in enumerate(body.bones)}; n1 = body.rest[bix["neck_01"]][:3, 3]
    print("face z range", V0[:, 2].min().round(3), V0[:, 2].max().round(3), "neck_01", n1.round(3))
    d = V0 - n1; r = np.linalg.norm(d[:, :2], axis=1)
    for z0 in np.arange(-0.06, 0.12, 0.02):
        m = (d[:, 2] > z0) & (d[:, 2] < z0 + 0.02); print("h %.2f: %d verts, r %.3f..%.3f" % (z0, m.sum(), r[m].min() if m.any() else 0, r[m].max() if m.any() else 0))
    z = np.load("output/pilot/keep13/debug_fit.npz"); G = z["GR"]; gd = G - n1; gr = np.linalg.norm(gd[:, :2], axis=1)
    near = (gr < 0.11) & (gd[:, 2] > -0.05) & (gd[:, 2] < 0.16); print("cloth near neck", near.sum(), "max h", gd[near, 2].max().round(3))
    hd = body.rest[bix["head"]][:3, 3]; top = V0[V0[:, 2] > V0[:, 2].max() - 0.25]
    print("head joint", hd.round(3), "face upper centroid", top.mean(0).round(3), "L0 centroid (UE cm)", L0.mean(0).round(1))
    print("ref neck_01 UE cm", ref["neck_01"][:3, 3].round(1), "ref head", ref["head"][:3, 3].round(1))
