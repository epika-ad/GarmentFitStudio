import numpy as np
from scipy.spatial import cKDTree
D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
CUR = np.load(D + "fit_cur_local.npy") * 100; c = np.load(D + "fezclr.npz"); OV, ON = c["OV"], c["ON"]; T = cKDTree(OV)
piv = CUR.mean(0); crown = OV[:, 0].max()
def place(F, phi, s, dy, dx):
    p = np.radians(phi); R = np.array([[np.cos(p), np.sin(p), 0], [-np.sin(p), np.cos(p), 0], [0, 0, 1]])
    return (F - piv) @ R.T * s + piv + np.array([dx, dy, 0])
def clr(F):
    _, i = T.query(F); return np.einsum("ij,ij->i", F - OV[i], ON[i])
def seat(phi, s, dy, tgt=0.35):
    dx = 3.0
    while dx > -10 and clr(place(CUR, phi, s, dy, dx - 0.1)).min() >= tgt: dx -= 0.1
    F = place(CUR, phi, s, dy, dx); return dx, F
res = []
for phi in (-6, -3, 0, 3, 6, 9):
    for s in (1.0, 1.03, 1.06):
        for dy in (-4, -3, -2.5, -2, -1.5, -1, 0):
            dx, F = seat(phi, s, dy); sc = clr(F); low = F[:, 0] < F[:, 0].min() + 3
            fr = F[F[:, 1] < F[:, 1].min() + 2]; bk = F[F[:, 1] > F[:, 1].max() - 2]
            res.append((phi, s, dy, dx, F[:, 0].max() - crown, np.median(sc[low]), fr[:, 0].min(), bk[:, 0].min()))
for r in sorted(res, key=lambda r: -r[4])[:20]:
    print("pitch %+3d scale %.2f dy %+.1f -> dx %+.1f, crown %.1f below top, brim gap median %.2f, front brim x %.1f back brim x %.1f" % r)
