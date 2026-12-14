import numpy as np
from scipy.spatial import cKDTree
D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"; d = np.load(D + "fezfit_local.npz")
FZ, NH, OH = d["FZ"] * 100, d["NH"] * 100, d["OH"] * 100; CUR = np.load(D + "fit_cur_local.npy") * 100
def vnorm(V, F):
    n = np.zeros_like(V); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for i in range(3): np.add.at(n, F[:, i], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
def prep(V, F):
    up = V[:, 0] > 2; return V[up], vnorm(V, F)[up]
NV, NN = prep(NH, d["nff"]); OV, ON = prep(OH, d["off"])
TN, TO = cKDTree(NV), cKDTree(OV)
def clr(F, V, N, T):
    dd, i = T.query(F); s = np.einsum("ij,ij->i", F - V[i], N[i]); return s
for tag, F, V, N, T in (("NEW", FZ, NV, NN, TN), ("CUR", CUR, OV, ON, TO)):
    s = clr(F, V, N, T); low = F[:, 0] < np.percentile(F[:, 0], 30)
    print(tag, "fez verts inside head %d, min clearance %.2f, low-band clearance median %.2f p10 %.2f" % ((s < 0).sum(), s.min(), np.median(s[low]), np.percentile(s[low], 10)))
    # where is the brim touching: front / back / sides
    for nm, sel in (("front", F[:, 1] < -3), ("back", F[:, 1] > 3), ("side", np.abs(F[:, 1]) <= 3)):
        m = sel & low; print("   %s low-band min clr %.2f" % (nm, s[m].min() if m.any() else -99))
np.savez(D + "fezclr.npz", OV=OV, ON=ON, NV=NV, NN=NN)
