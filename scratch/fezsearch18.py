import numpy as np
from scipy.spatial import cKDTree
D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
CUR = np.load(D + "fit_cur_local.npy") * 100; c = np.load(D + "fezclr.npz"); OV, ON = c["OV"], c["ON"]; T = cKDTree(OV)
piv = CUR.mean(0)
def place(F, phi, s, dy, dx):
    p = np.radians(phi); R = np.array([[np.cos(p), np.sin(p), 0], [-np.sin(p), np.cos(p), 0], [0, 0, 1]])
    return (F - piv) @ R.T * s + piv + np.array([dx, dy, 0])
def clr(F):
    _, i = T.query(F); return np.einsum("ij,ij->i", F - OV[i], ON[i])
crown = OV[:, 0].max()
def seat(phi, s, dy, target=0.25):
    lo, hi = -12.0, 4.0   # dx: bisection for the lowest drop with min clearance >= target
    for _ in range(25):
        m = (lo + hi) / 2; ok = clr(place(CUR, phi, s, dy, m)).min() >= target
        if ok: hi = m
        else: lo = m
    F = place(CUR, phi, s, dy, hi); s_ = clr(F); low = F[:, 0] < np.percentile(F[:, 0], 30)
    fr = F[F[:, 1] < -6]; bk = F[F[:, 1] > 6]
    return hi, F[:, 0].max() - crown, s_[low], fr[:, 0].min(), bk[:, 0].min()
print("current: crown %.1f below top" % (CUR[:, 0].max() - crown))
res = []
for phi in (-4, 0, 4, 8, 12, 16):
    for s in (1.0, 1.03, 1.06, 1.09):
        for dy in (-1.5, 0, 1.5):
            dx, depth, lc, fz, bz = seat(phi, s, dy)
            res.append((phi, s, dy, dx, depth, np.median(lc), fz, bz))
for r in sorted(res, key=lambda r: -r[4])[:25]:
    print("pitch %+3d scale %.2f dy %+.1f -> drop %.2f, crown %.1f below top, brim gap median %.2f, front brim x %.1f back brim x %.1f" % r)
