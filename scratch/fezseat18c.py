import sys, numpy as np; sys.path.insert(0, ".")
from scipy.spatial import cKDTree
if __name__ == "__main__":
    from garmentfit.io import worker
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
    f = worker.call("load_body", D + sys.argv[1]); H = f.rest[f.bones.index("head")]; Mi = np.linalg.inv(H); L = (f.verts @ Mi[:3, :3].T + Mi[:3, 3]) * 100
    c = np.load(D + "fezclr.npz"); SV = c["OV"] + np.array([-1.5, 0, 0]); SN = c["ON"]; T = cKDTree(SV)
    bw = np.random.default_rng(0).dirichlet([1, 1, 1], size=(len(f.faces), 30))
    low = L[:, 0] < np.percentile(L[:, 0], 35)
    def rep(G, tag):
        P = np.einsum("fkj,fjc->fkc", bw, G[f.faces]).reshape(-1, 3); _, i = T.query(P); s = np.einsum("ij,ij->i", P - SV[i], SN[i])
        lowP = P[:, 0] < np.percentile(P[:, 0], 40)
        out = []
        for nm, m in (("front", P[:, 1] < -6), ("back", P[:, 1] > 5), ("left", P[:, 2] > 5), ("right", P[:, 2] < -5)):
            mm = m & lowP; out.append("%s %.1f" % (nm, s[mm].min() if mm.any() else 99))
        print(tag, "lowest gap by side (cm):", ", ".join(out), "| min %.2f" % s.min()); return s.min()
    rep(L, "now:")
    piv = L[low].mean(0)
    best = None
    for phi in [-9.0]:
        p = np.radians(phi); R = np.array([[np.cos(p), np.sin(p), 0], [-np.sin(p), np.cos(p), 0], [0, 0, 1]])   # front (-y) goes down
        G = (L - piv) @ R.T + piv
        lo, hi = -4.0, 4.0
        for _ in range(20):
            m = (lo + hi) / 2; P = np.einsum("fkj,fjc->fkc", bw, (G + [m, 0, 0])[f.faces]).reshape(-1, 3); _, i = T.query(P)
            if np.einsum("ij,ij->i", P - SV[i], SN[i]).min() >= 0.3: hi = m
            else: lo = m
        G = G + [hi, 0, 0]; print("pitch %4.1f drop %.2f" % (phi, -hi), end="  "); rep(G, "")
        np.save(D + "seat_m%d.npy" % (-phi), G)
