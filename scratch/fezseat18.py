import sys, numpy as np
from scipy.spatial import cKDTree
D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"; c = np.load(D + "fezclr.npz"); OV, ON = c["OV"], c["ON"]; T = cKDTree(OV)
d = np.load(D + "fezfit_local.npz"); FF = d["ff"]; CUR = np.load(D + "fit_cur_local.npy") * 100; piv = CUR.mean(0)
bw = np.random.default_rng(0).dirichlet([1, 1, 1], size=(len(FF), 30))
def place(phi, s, dy, dx):
    p = np.radians(phi); R = np.array([[np.cos(p), np.sin(p), 0], [-np.sin(p), np.cos(p), 0], [0, 0, 1]])
    return (CUR - piv) @ R.T * s + piv + np.array([dx, dy, 0])
def mc(F):
    P = np.einsum("fkj,fjc->fkc", bw, F[FF]).reshape(-1, 3); _, i = T.query(P); return np.einsum("ij,ij->i", P - OV[i], ON[i]).min()
tgt = 0.3
for phi in (3, 5, 7, 9):
    for s in (1.04, 1.06, 1.08, 1.10):
        for dy in (-2.0, -1.5, -1.0, -0.5):
            dx = 3.0
            while dx > -8 and mc(place(phi, s, dy, dx - 0.1)) >= tgt: dx -= 0.1
            F = place(phi, s, dy, dx); fr = F[F[:, 1] < F[:, 1].min() + 2][:, 0].min(); bk = F[F[:, 1] > F[:, 1].max() - 2][:, 0].min()
            print("p%d s%.2f dy%+.1f dx%+.1f  brim front x %.1f back x %.1f top x %.1f" % (phi, s, dy, dx, fr, bk, F[:, 0].max()), flush=True)
