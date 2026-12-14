import numpy as np
D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"; d = np.load(D + "fezfit_local.npz")
FZ, NH, OH = d["FZ"] * 100, d["NH"] * 100, d["OH"] * 100; CUR = np.load(D + "fit_cur_local.npy") * 100
def axis(F):
    best = None
    for th in np.radians(np.arange(0, 41, 1.0)):
        for ph in np.radians(np.arange(0, 360, 5.0)):
            a = np.array([np.cos(th), np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph)])
            h = F @ a; n = (h > h.max() - 0.25).sum(); nb = (h < h.min() + 0.25).sum()
            if best is None or n + nb > best[0]: best = (n + nb, a)
    return best[1]
def stats(tag, F, Hd):
    a = axis(F); h = F @ a; hb, ht = h.min(), h.max()
    ring = F[h < hb + 0.4]; c = ring.mean(0)
    r = np.linalg.norm((F - c) - np.outer(h - hb, a), axis=1)
    side = (h > hb + 0.8) & (h < ht - 0.8); k = np.polyfit(h[side] - hb, r[side], 1)
    hh = Hd @ a - hb; rr = np.linalg.norm((Hd - c) - np.outer(hh, a), axis=1)
    m = (hh > 0) & (hh < ht - hb); out = rr[m] - np.polyval(k, hh[m])
    tilt = np.degrees(np.arccos(a[0])); fwd = -a[1]
    print("%s: axis %s (tilt %.1f deg, toward %s), brim centre %s, height %.1f, brim r %.1f top r %.1f, crown %.1f below top, head through wall %d (worst %.2f)" % (
        tag, np.round(a, 3), tilt, "front" if fwd > 0 else "back", np.round(c, 1), ht - hb, np.polyval(k, 0), np.polyval(k, ht - hb), ht - (Hd @ a).max(), (out > 0).sum(), out.max() if len(out) else 0))
    return a, c, k, hb, ht
stats("NEW/new", FZ, NH); stats("CUR/old", CUR, OH)
# forehead/brow landmarks: front-most scalp point at several heights
for tag, Hd in (("new", NH), ("old", OH)):
    mid = Hd[np.abs(Hd[:, 2]) < 1]
    for x in (8, 10, 12, 14, 16):
        s = mid[np.abs(mid[:, 0] - x) < 0.5]; print(tag, "x=%d front y %.1f back y %.1f" % (x, s[:, 1].min(), s[:, 1].max()))
