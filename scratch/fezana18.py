import numpy as np
from scipy.spatial import cKDTree
D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"; d = np.load(D + "fezfit_local.npz")
FZ, NH, OH = d["FZ"] * 100, d["NH"] * 100, d["OH"] * 100; CUR = np.load(D + "fit_cur_local.npy") * 100
nose_n = NH[(NH[:, 0] > -8) & (NH[:, 0] < 0)]; print("forward is", "+y" if abs(nose_n[:, 1].max()) > abs(nose_n[:, 1].min()) else "-y", nose_n[:, 1].min(), nose_n[:, 1].max())
def axis(F):
    # fez axis: the bottom opening ring and top cap; bottom = verts on the open rim
    c = F.mean(0); U, S, Vt = np.linalg.svd(F - c); a = Vt[0]
    if a[0] < 0: a = -a
    return c, a
def report(tag, F, Hd):
    c, a = axis(F); h = (F - c) @ a; hb = h.min()
    ring = F[h < hb + 1.0]
    t = cKDTree(Hd); dist, _ = t.query(ring)
    # inside/outside: head point radial distance vs fez radius at that height
    hh = (Hd - c) @ a; r = np.linalg.norm((Hd - c) - np.outer(hh, a), axis=1)
    hf = h; rf = np.linalg.norm((F - c) - np.outer(hf, a), axis=1)
    bins = np.linspace(hb, h.max(), 15); poke = 0; worst = 0
    for i in range(len(bins) - 1):
        m = (hf >= bins[i]) & (hf < bins[i + 1]); mh = (hh >= bins[i]) & (hh < bins[i + 1])
        if m.sum() < 3 or mh.sum() == 0: continue
        R = np.percentile(rf[m], 10); ex = r[mh] - R; poke += (ex > 0).sum(); worst = max(worst, ex.max())
    # head points below the ring plane but inside its radius (how deep the head goes into the fez)
    crown_in = (Hd @ a).max() - (ring @ a).mean()
    print("%s: axis %s, brim ring mean %s, brim->scalp gap median %.2f min %.2f max %.2f cm; head points outside the fez wall %d (worst %.2f cm); crown %.1f cm above the brim; fez height %.1f, brim radius %.1f" % (
        tag, np.round(a, 2), np.round(ring.mean(0), 1), np.median(dist), dist.min(), dist.max(), poke, worst, crown_in, h.max() - hb, np.median(rf[h < hb + 1])))
report("NEW fez on new head", FZ, NH)
report("CURRENT fit on old head", CUR, OH)
