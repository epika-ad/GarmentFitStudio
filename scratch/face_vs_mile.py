import sys, numpy as np
sys.path.insert(0, ".")
from scipy.spatial import cKDTree
from garmentfit.io import worker
if __name__ == "__main__":
    D = "C:/Users/user/Documents/CharacterFix/work/oldslim/"
    d = np.load(D + "faces.npz"); A, AF, Auv, am = d["av"], d["af"], d["auv"], d["am"]
    res = {}
    for nm, f in (("mile", "mile_face.fbx"), ("new", "new_face.fbx")):
        m = worker.call("load_body", D + f)
        def vuv(V, F, UV, sel):
            u = np.full((len(V), 2), np.nan); u[F[sel].ravel()] = UV[sel].reshape(-1, 2); return u
        ua = vuv(A, AF, Auv, am == 0); ub = vuv(m.verts, m.faces, m.uv, m.mat == 0)
        ia = np.where(~np.isnan(ua[:, 0]))[0]; ib = np.where(~np.isnan(ub[:, 0]))[0]
        dd, j = cKDTree(ub[ib]).query(ua[ia]); X = A[ia]; Y = m.verts[ib[j]]
        mx, my = X.mean(0), Y.mean(0); U, S, Vt = np.linalg.svd((Y - my).T @ (X - mx)); R = U @ Vt; s = S.sum() / ((X - mx) ** 2).sum()
        Ya = (Y - my) @ R / s + mx   # other face aligned onto old Ismail
        e = np.linalg.norm(Ya - X, axis=1) * 1000
        print("%s vs old Ismail: shape difference median %.1f mm, 90%% %.1f mm, max %.1f mm (size ratio %.3f)" % (nm, np.median(e), np.percentile(e, 90), e.max(), 1 / s))
