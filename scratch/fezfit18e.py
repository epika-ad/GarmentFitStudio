import sys, numpy as np
from scipy.spatial import cKDTree
D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
CUR = np.load(D + "fit_cur_local.npy") * 100; c = np.load(D + "fezclr.npz"); d = np.load(D + "fezfit_local.npz"); FF = d["ff"]
OFF = np.array([-1.5, 0, 0])                    # in-game face sits 1.5 cm lower on the head bone than the exported face
OV = c["OV"] + OFF; ON = c["ON"]; T = cKDTree(OV)
PITCH, WZ, WY, CY, TILT = [float(v) for v in sys.argv[1:6]]
piv = CUR.mean(0); p = np.radians(PITCH); R = np.array([[np.cos(p), np.sin(p), 0], [-np.sin(p), np.cos(p), 0], [0, 0, 1]])
F = (CUR - piv) @ R.T + piv
F = (F - F.mean(0)) * np.array([1, WY, WZ]) + F.mean(0)
t = np.radians(TILT); a = np.array([np.cos(t), np.sin(t), 0])          # fez axis: up, leaning back by TILT
h = F @ a; ring = F[h < h.min() + 1.0]
F = F + np.array([0, CY - ring[:, 1].mean() + 0 * 0, -0.14 - ring[:, 2].mean()]) * np.array([0, 1, 1])
bw = np.random.default_rng(0).dirichlet([1, 1, 1], size=(len(FF), 20))
_t = np.radians(12); _a = np.array([np.cos(_t), np.sin(_t), 0]); _P = np.einsum("fkj,fjc->fkc", bw, CUR[FF]).reshape(-1, 3); _h = _P @ _a; _h0 = (CUR @ _a).min(); _H = (CUR @ _a).max() - _h0
_c = CUR[(CUR @ _a) < _h0 + 1.5].mean(0); _r = np.linalg.norm((_P - _c) - np.outer((_P - _c) @ _a, _a), axis=1)
WALL = _r > 0.85 * (9.4 + (7.1 - 9.4) * (_h - _h0) / _H)
def mc(G):
    P = np.einsum("fkj,fjc->fkc", bw, G[FF]).reshape(-1, 3)[WALL]; _, i = T.query(P); s = np.einsum("ij,ij->i", P - OV[i], ON[i]); return s
s4 = mc(F + [4.0, 0, 0]); Pd = np.einsum("fkj,fjc->fkc", bw, (F + [4.0, 0, 0])[FF]).reshape(-1, 3)[WALL]; print("at +4: min %.2f at %s" % (s4.min(), np.round(Pd[s4.argmin()], 1)))
dx = 4.0
while dx > -10 and mc(F + [dx - 0.1, 0, 0]).min() >= 0.2: dx -= 0.1
G = F + [dx, 0, 0]; s = mc(G)
b = G[(G @ a) < (G @ a).min() + 1.0]
skin = lambda x: OV[np.abs(OV[:, 0] - x) < 0.4]
fr, bk = G[G[:, 1] < G[:, 1].min() + 1.5][:, 0].min(), G[G[:, 1] > G[:, 1].max() - 1.5][:, 0].min()
print("drop %.1f | brim front x %.1f back x %.1f (in-game skull coords) | brim width %.1f length %.1f | head at front-brim height: width %.1f length %.1f | gap: median low band %.2f" % (
    dx, fr, bk, np.ptp(b[:, 2]), np.ptp(b[:, 1]), np.ptp(skin(fr)[:, 2]), np.ptp(skin(fr)[:, 1]), np.median(s[s < 3])))
# brow height for reference
mid = OV[np.abs(OV[:, 2] - 3) < 0.5]; print("in-game skull top x %.1f" % OV[:, 0].max())
np.save(D + "fit5_local.npy", G / 100)
