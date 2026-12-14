import sys, numpy as np
sys.path.insert(0, ".")
if __name__ == "__main__":
    d = np.load("scratch/run_G03/debug_fit.npz"); G, F, keep, rbf = d["GR"], d["F"], d["keep"], d["removed_by_fit"]
    cen = G[F].mean(1)
    m = (np.abs(cen[:, 0]) < 0.08) & (cen[:, 1] > 0.05) & (cen[:, 2] > 0.6) & (cen[:, 2] < 0.95)
    print("back-hem area triangles", m.sum(), "removed by fit", (m & rbf).sum(), "removed later", (m & ~keep & ~rbf).sum())
    print(np.round(cen[m & ~keep], 3))
