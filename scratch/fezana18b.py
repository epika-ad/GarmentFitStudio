import numpy as np
D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"; d = np.load(D + "fezfit_local.npz")
FZ, NH, OH, FF = d["FZ"] * 100, d["NH"] * 100, d["OH"] * 100, d["ff"]; CUR = np.load(D + "fit_cur_local.npy") * 100
# brim = boundary edge loop of the fez mesh
from collections import Counter
_, inv = np.unique(np.round(FZ, 2), axis=0, return_inverse=True); inv = inv.ravel(); FFw = inv[FF]
E = Counter(); [E.update([tuple(sorted((f[i], f[(i + 1) % 3]))) for i in range(3)]) for f in FFw]
bw = {v for e, c in E.items() if c == 1 for v in e}; bv = [i for i in range(len(FZ)) if inv[i] in bw]
print("boundary verts", len(bv))
def frame(F):
    B = F[bv]; c = B.mean(0); U, S, Vt = np.linalg.svd(B - c); a = Vt[2]
    if (F.mean(0) - c) @ a < 0: a = -a
    return c, a
def wall(F):
    c, a = frame(F); h = (F - c) @ a; r = np.linalg.norm((F - c) - np.outer(h, a), axis=1)
    top = h.max(); rb = np.median(r[np.abs(h) < 0.5]); side = (h > 0.5) & (h < top - 0.5)
    k = np.polyfit(h[side], r[side], 1) if side.sum() > 5 else [0, rb]
    return c, a, top, rb, k
def stats(tag, F, Hd):
    c, a, top, rb, k = wall(F); hh = (Hd - c) @ a; r = np.linalg.norm((Hd - c) - np.outer(hh, a), axis=1)
    m = (hh > 0) & (hh < top); R = np.polyval(k, hh[m]); out = r[m] - R
    print("%s: brim c %s axis %s tilt from head-up %.1f deg (fwd comp %.2f); height %.1f brim r %.1f top r %.1f; crown below top %.1f; head points through wall %d worst %.2f cm" % (
        tag, np.round(c, 1), np.round(a, 2), np.degrees(np.arccos(a[0])), a[1], top, rb, np.polyval(k, top), top - hh.max(), (out > 0).sum(), out.max()))
stats("NEW on new head", FZ, NH); stats("CURRENT on old head", CUR, OH)
