import numpy as np
from scipy.spatial import cKDTree
D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"; c = np.load(D + "fezclr.npz"); OV, ON = c["OV"], c["ON"]; T = cKDTree(OV)
d = np.load(D + "fezfit_local.npz"); FF = d["ff"]; CUR = np.load(D + "fit_cur_local.npy") * 100; piv = CUR.mean(0)
bw = np.random.default_rng(0).dirichlet([1, 1, 1], size=(len(FF), 12))
def place(phi, s, dy, dx):
    p = np.radians(phi); R = np.array([[np.cos(p), np.sin(p), 0], [-np.sin(p), np.cos(p), 0], [0, 0, 1]])
    return (CUR - piv) @ R.T * s + piv + np.array([dx, dy, 0])
def mc(F):
    P = np.einsum("fkj,fjc->fkc", bw, F[FF]).reshape(-1, 3); _, i = T.query(P); return np.einsum("ij,ij->i", P - OV[i], ON[i]).min()
for phi in (8, 12):
    for s in (1.12, 1.16, 1.20):
        for dy in (-2.5, -1.5):
            lo, hi = -10.0, 4.0
            # step down from above in 0.25 steps (first contact)
            dx = 4.0
            while dx > -10 and mc(place(phi, s, dy, dx - 0.25)) >= 0.2: dx -= 0.25
            F = place(phi, s, dy, dx); fr = F[F[:, 1] < F[:, 1].min() + 2][:, 0].min(); bk = F[F[:, 1] > F[:, 1].max() - 2][:, 0].min()
            print("p%d s%.2f dy%+.1f dx%+.2f front %.1f back %.1f" % (phi, s, dy, dx, fr, bk), flush=True)
