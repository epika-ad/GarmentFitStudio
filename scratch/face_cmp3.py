import numpy as np
from scipy.spatial import cKDTree
D = "C:/Users/user/Documents/CharacterFix/work/oldslim/"
d = np.load(D + "faces.npz")
av, af, bv, bf, auv, buv, am, bm = (d[k] for k in ("av", "af", "bv", "bf", "auv", "buv", "am", "bm"))
print("old mats", list(d["an"]), np.bincount(am)); print("new mats", list(d["bn"]), np.bincount(bm))
ha = np.bincount(am).argmax(); hb = np.bincount(bm).argmax()
def vert_uv(V, F, UV, sel):
    vi = F[sel].ravel(); uv = UV[sel].reshape(-1, 2); u = np.full((len(V), 2), np.nan); u[vi] = uv; return u
ua = vert_uv(av, af, auv, am == ha); ub = vert_uv(bv, bf, buv, bm == hb)
ia = np.where(~np.isnan(ua[:, 0]))[0]; ib = np.where(~np.isnan(ub[:, 0]))[0]
dist, j = cKDTree(ub[ib]).query(ua[ia]); print("head verts old %d new %d, uv match dist p50 %.2e p99 %.2e max %.2e" % (len(ia), len(ib), np.median(dist), np.percentile(dist, 99), dist.max()))
np.savez(D + "map.npz", ia=ia, ib=ib[j], dist=dist)
