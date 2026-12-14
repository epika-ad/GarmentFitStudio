import sys, json, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.core import uepose
    from garmentfit.core.necktuck import tuck
    from scipy.spatial import cKDTree
    run, facej, posej, out = sys.argv[1:5]
    body = worker.call("load_body", Library().files("Officials (O06)")["body"])
    J = json.load(open(posej)); ref_l = J["ref_local"]; ref = {}
    def comp(n):
        if n in ref: return ref[n]
        M = uepose._m(ref_l[n]["t"]); p = ref_l[n]["parent"]; ref[n] = (comp(p) @ M) if p in ref_l else M; return ref[n]
    names = [n for n in body.bones if n in ref_l]; [comp(n) for n in names]
    s, R, t = uepose._umeyama(np.array([ref[n][:3, 3] for n in names]), np.array([body.rest[body.bones.index(n)][:3, 3] for n in names]))
    A = s * R; Ai = np.linalg.inv(A)
    FJ = json.load(open(facej)); L0 = np.array(FJ["lods"][0])
    V0 = L0 @ A.T + t
    z = np.load(run + "/debug_fit.npz"); G = z["GR"]; F = z["F"][z["keep"]]
    bix = {n: i for i, n in enumerate(body.bones)}; n1 = body.rest[bix["neck_01"]][:3, 3]; hd = body.rest[bix["head"]][:3, 3]
    mv = tuck(V0, G, F, n1, hd - n1)
    res = {"path": FJ["path"], "lods": []}
    for k, L in enumerate(FJ["lods"]):
        L = np.array(L)
        if k == 0: d = mv
        else:
            dd, j = cKDTree(L0).query(L); d = mv[j] * np.clip((0.02 - dd / 100) / 0.02, 0, 1)[:, None] if False else mv[j]
        res["lods"].append((d @ Ai.T).tolist())        # fit-space move -> engine local (cm)
    json.dump(res, open(out, "w")); print("written", out, [len(l) for l in res["lods"]])
