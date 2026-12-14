import itertools, numpy as np
from scipy.spatial import cKDTree
D = "C:/Users/user/Documents/CharacterFix/work/oldslim/"
x = np.load(D + "disp_slim_35.npy"); A, disp = x[:, :3], x[:, 3:]
P0 = np.loadtxt(D + "ue_lod0.txt")
tA = cKDTree(A); best = None
for perm in itertools.permutations(range(3)):
    for sg in itertools.product((1, -1), repeat=3):
        R = np.zeros((3, 3))
        for i in range(3): R[i, perm[i]] = sg[i]
        if np.linalg.det(R) < 0 and False: continue
        p = (P0 @ R.T) * 0.01; t = A.mean(0) - p.mean(0)
        for _ in range(4):
            dd, j = tA.query(p + t); close = dd < np.percentile(dd, 60); t += np.median(A[j[close]] - (p + t)[close], 0)
        dd, _ = tA.query(p + t); sc = np.median(dd)
        if best is None or sc < best[0]: best = (sc, R, t)
sc, R, t = best; print("fit residual median %.2f mm" % (1000 * sc)); print(R, t)
for lod in range(8):
    P = np.loadtxt(D + "ue_lod%d.txt" % lod); p = (P @ R.T) * 0.01 + t
    dd, j = tA.query(p, k=6)
    w = np.exp(-(dd / 0.003) ** 2) * (dd < 0.012); ws = w.sum(1)
    dfit = (w[..., None] * disp[j]).sum(1) / np.maximum(ws, 1e-9)[:, None] * np.clip(ws / 0.5, 0, 1)[:, None]
    due = (dfit @ R) / 0.01            # back to UE cm (R orthonormal: inverse = transpose)
    np.savetxt(D + "ue_disp_lod%d.txt" % lod, due, fmt="%.5f")
    n = np.linalg.norm(due, axis=1); print("lod %d verts %d moved>0.5mm %d max %.2f mm" % (lod, len(P), (n > 0.05).sum(), 10 * n.max()))
