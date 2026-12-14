import sys, pickle, numpy as np
sys.path.insert(0, ".")
if __name__ == "__main__":
    body = pickle.load(open("scratch/body.pkl", "rb"))
    d = np.load("scratch/run_G03/debug_fit.npz"); G, F, keep, rbf = d["GR"], d["F"], d["keep"], d["removed_by_fit"]
    al = d["aligned"]
    cen = G[F].mean(1)
    # the hole: back of right thigh around z 0.6-0.8, y > 0 (back), x < 0 (right side of character = -x?)
    for nm, m in (("removed by fit (webs)", rbf), ("removed later", ~keep & ~rbf)):
        c = cen[m]
        print(nm, m.sum())
        H, xe, ze = np.histogram2d(c[:, 0], c[:, 2], bins=[np.linspace(-0.4, 0.4, 9), np.linspace(0, 1.6, 9)])
        print(np.flipud(H.T.astype(int)))
    # stretch of fit-removed triangles relative to aligned
    r = (np.linalg.norm(G[F] - G[F][:, [1, 2, 0]], axis=2) / (np.linalg.norm(al[F] - al[F][:, [1, 2, 0]], axis=2) + 1e-9)).max(1)
    back_thigh = (cen[:, 2] > 0.55) & (cen[:, 2] < 0.85) & (cen[:, 1] > 0.0)
    print("back-thigh removed:", (back_thigh & ~keep).sum(), "stretch of those:", np.round(np.percentile(r[back_thigh & ~keep], [0, 50, 100]), 2) if (back_thigh & ~keep).any() else "-")
    print("aligned edge lengths there (cm):", np.round(100 * np.percentile(np.linalg.norm(al[F] - al[F][:, [1, 2, 0]], axis=2)[back_thigh & ~keep].max(1), [0, 50, 100]), 2) if (back_thigh & ~keep).any() else "-")
