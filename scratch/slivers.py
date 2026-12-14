import sys, os, numpy as np; sys.path.insert(0, ".")
z = np.load(os.path.join(sys.argv[1], "debug_fit.npz")); G, A, F = z["GR"], z["aligned"], z["F"][z["keep"]]
e = np.linalg.norm(G[F] - G[F][:, [1, 2, 0]], axis=2); e0 = np.linalg.norm(A[F] - A[F][:, [1, 2, 0]], axis=2)
bad = (e.max(1) > 0.30) | (((e / (e0 + 1e-9)).max(1) > 4.0) & (e.max(1) > 0.04))
c = G[F[bad]].mean(1); print("slivers", bad.sum())
for q in np.round(c[:: max(1, len(c) // 15)], 2): print(q)
print("stretch ratio max", (e / (e0 + 1e-9)).max().round(1), "longest edge cm", (100 * e.max()).round(1))
