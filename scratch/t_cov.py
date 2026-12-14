import sys, pickle, numpy as np, trimesh
sys.path.insert(0, ".")
from garmentfit.core.qa import mesh_normals
if __name__ == "__main__":
    body = pickle.load(open("scratch/body.pkl", "rb"))
    d = np.load("scratch/run_G03/debug_fit.npz"); G, F, keep = d["GR"], d["F"], d["keep"]
    dom = np.array([body.bones[i] for i in body.w_idx[:, 0]]); legs = np.array([x.startswith(("thigh", "calf")) for x in dom])
    BN = mesh_normals(body.verts, body.faces); idx = np.where(legs & (body.verts[:, 2] > body.verts[:, 2].min() + 0.03))[0]
    tm = trimesh.Trimesh(G, F[keep], process=False); hit = tm.ray.intersects_any(body.verts[idx] + BN[idx] * 5e-4, BN[idx])
    miss = body.verts[idx[~hit]]
    print("uncovered", len(miss), "of", len(idx)); print(np.round(miss[np.argsort(miss[:, 2])], 3)[:: max(1, len(miss) // 15)])
    # removed triangles near those points
    cen = G[F].mean(1); from scipy.spatial import cKDTree
    if len(miss):
        dd, j = cKDTree(cen[~keep]).query(miss); print("distance to nearest removed triangle (cm):", np.round(np.percentile(100 * dd, [0, 50, 100]), 1))
