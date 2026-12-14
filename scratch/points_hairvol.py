# points_hairvol.py <hair_points.npy (fit space)> <in_colliders.npz> <out_dir>   (16 Nov, Marigo's own long groom: no helmet mesh exists)
# Hair volume for the shami drape from the groom's strand points: 1.2 cm voxels holding >= 2 points, the boundary voxels become small
# cubes (proc_any.py only ray-casts the hair mesh, it does not need a closed surface). Saved as HV/HT next to the original head colliders.
import sys, os, numpy as np
src, incol, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
VS = float(os.environ.get("VOX", "0.012"))
P = np.load(src).reshape(-1, 3)
q = np.floor(P / VS).astype(np.int64); u, cnt = np.unique(q, axis=0, return_counts=True); occ = u[cnt >= 2]
S = set(map(tuple, occ))
nb = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
bd = np.array([v for v in occ if any((v[0] + a, v[1] + b, v[2] + c) not in S for a, b, c in nb)])
cube_v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
cube_f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
V = (bd[:, None, :] + cube_v[None]) * VS; V = V.reshape(-1, 3)
F = (cube_f[None] + 8 * np.arange(len(bd))[:, None, None]).reshape(-1, 3)
C = dict(np.load(incol)); C["HV"] = V; C["HT"] = F
np.savez(out + "/colliders.npz", **C)
print("hair points %d, voxels %d, boundary %d, cubes tris %d, hair z %.3f..%.3f (face top %.3f)" % (len(P), len(occ), len(bd), len(F), V[:, 2].min(), V[:, 2].max(), C["FV"][:, 2].max()))
