import sys, numpy as np
from PIL import Image, ImageDraw
D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
CUR = np.load(D + "fit_cur_local.npy") * 100; d = np.load(D + "fezfit_local.npz"); OH = d["OH"] * 100; NH = d["NH"] * 100; FZ = d["FZ"] * 100
phi, s, dy, dx = [float(v) for v in sys.argv[1:5]]; out = sys.argv[5]
piv = CUR.mean(0); p = np.radians(phi); R = np.array([[np.cos(p), np.sin(p), 0], [-np.sin(p), np.cos(p), 0], [0, 0, 1]])
F = (CUR - piv) @ R.T * s + piv + np.array([dx, dy, 0])
np.save(D + "fit_try_local.npy", F / 100)
FF = d["ff"]; rng = np.random.default_rng(0); bw = rng.dirichlet([1, 1, 1], size=(len(FF), 60))
def dense(P): return np.einsum("fkj,fjc->fkc", bw, P[FF]).reshape(-1, 3)
F_d = dense(F); FZ_d = dense(FZ)
K = 14; W = 40 * K
img = Image.new("RGB", (2 * W, 2 * W), "white"); dr = ImageDraw.Draw(img)
def pt(ox, oy, u, v, col, r):
    X = ox + W / 2 + u * K; Y = oy + W - (v + 5) * K; dr.ellipse([X - r, Y - r, X + r, Y + r], fill=col)
for row, (Hd, Fz, t) in enumerate(((NH, FZ_d, "NEW Ismail"), (OH, F_d, "OLD Ismail p%g s%g dy%g dx%g" % (phi, s, dy, dx)))):
    oy = row * W
    for col, (sel_h, sel_f, uh, uf) in enumerate(((np.abs(Hd[:, 2]) < 0.4, np.abs(Fz[:, 2]) < 0.3, -Hd[:, 1], -Fz[:, 1]),
                                                  (np.abs(Hd[:, 1] + 2) < 0.4, np.abs(Fz[:, 1] + 2) < 0.3, Hd[:, 2], Fz[:, 2]))):
        ox = col * W
        for u, v in zip(uh[sel_h], Hd[sel_h, 0]): pt(ox, oy, u, v, (0, 0, 0), 1)
        for u, v in zip(uf[sel_f], Fz[sel_f, 0]): pt(ox, oy, u, v, (220, 0, 0), 1.5)
        dr.text((ox + 10, oy + 10), t + (" side, face right" if col == 0 else " front"), fill=(0, 0, 200))
        for g in range(0, 35, 5): Y = oy + W - (g + 5) * K; dr.line([ox, Y, ox + W, Y], fill=(220, 220, 220)); dr.text((ox + 2, Y - 12), str(g), fill=(150, 150, 150))
img.save(out)
