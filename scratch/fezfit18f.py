import sys, numpy as np
from PIL import Image, ImageDraw
D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
CUR = np.load(D + "fit_cur_local.npy") * 100; d = np.load(D + "fezfit_local.npz"); FF = d["ff"]; OH = d["OH"] * 100 + np.array([-1.5, 0, 0])   # in-game skull
PITCH, SY, SZ, BX, BY, BZ = [float(v) for v in sys.argv[1:7]]; out = sys.argv[7]
piv = CUR.mean(0); p = np.radians(PITCH); R = np.array([[np.cos(p), np.sin(p), 0], [-np.sin(p), np.cos(p), 0], [0, 0, 1]])
F = (CUR - piv) @ R.T + piv
t = np.radians(12 - PITCH); a = np.array([np.cos(t), np.sin(t), 0])
ring = F[(F @ a) < (F @ a).min() + 1.5]; rc = (ring.min(0) + ring.max(0)) / 2; rc[0] = ring[:, 0].mean()
F = (F - rc) * np.array([1, SY, SZ]) + np.array([BX, BY, BZ])        # brim-ring centre placed at (BX,BY,BZ) in in-game skull coords
np.save(D + "fit5_local.npy", (F + np.array([1.5, 0, 0])) / 100)     # back to file coords (ref face) for baking
h = F @ a; ring = F[h < h.min() + 1.0]
rr = ring; print("brim box centre %s" % np.round((rr.min(0) + rr.max(0)) / 2, 1)); print("brim centre %s, brim width %.1f length %.1f, front x %.1f back x %.1f, top x %.1f" % (np.round(ring.mean(0), 1), np.ptp(ring[:, 2]), np.ptp(ring[:, 1]), ring[ring[:, 1].argmin(), 0], ring[ring[:, 1].argmax(), 0], F[:, 0].max()))
bw = np.random.default_rng(0).dirichlet([1, 1, 1], size=(len(FF), 60)); Fd = np.einsum("fkj,fjc->fkc", bw, F[FF]).reshape(-1, 3)
K = 16; W = 34 * K; img = Image.new("RGB", (3 * W, W), "white"); dr = ImageDraw.Draw(img)
def pt(ox, u, v, col, r): X = ox + W / 2 + u * K; Y = W - (v + 4) * K; dr.ellipse([X - r, Y - r, X + r, Y + r], fill=col)
views = (("side (face right)", np.abs(OH[:, 2]) < 0.4, np.abs(Fd[:, 2]) < 0.3, lambda P: -P[:, 1] - 2),
         ("front slice", np.abs(OH[:, 1] + 2) < 0.4, np.abs(Fd[:, 1] + 2) < 0.3, lambda P: P[:, 2]),
         ("side slice z=5", np.abs(OH[:, 2] - 5) < 0.4, np.abs(Fd[:, 2] - 5) < 0.3, lambda P: -P[:, 1] - 2))
for k, (nm, mh, mf, U) in enumerate(views):
    ox = k * W
    for u, v in zip(U(OH[mh]), OH[mh, 0]): pt(ox, u, v, (0, 0, 0), 1)
    for u, v in zip(U(Fd[mf]), Fd[mf, 0]): pt(ox, u, v, (220, 0, 0), 1.5)
    dr.text((ox + 8, 8), nm, fill=(0, 0, 200))
    for g in range(0, 30, 5): Y = W - (g + 4) * K; dr.line([ox, Y, ox + W, Y], fill=(225, 225, 225)); dr.text((ox + 2, Y - 12), str(g), fill=(150, 150, 150))
img.save(out)
