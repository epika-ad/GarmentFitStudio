import sys, numpy as np
d = np.load(sys.argv[1]); G, A, F, keep = d["GR"], d["aligned"], d["F"][d["keep"]], d["keep"]
e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
r = np.linalg.norm(G[e[:, 0]] - G[e[:, 1]], axis=1) / (np.linalg.norm(A[e[:, 0]] - A[e[:, 1]], axis=1) + 1e-9)
bad = r > 1.5; print("stretched %.2f%%" % (100 * bad.mean()))
z = G[e[bad, 0], 2]; h, ed = np.histogram(z, bins=12); print(" ".join("%.2f:%d" % (ed[i], h[i]) for i in range(12)))
zr = G[e[:, 0], 2]; h2, _ = np.histogram(zr, bins=ed); print("all ", " ".join("%d" % x for x in h2))
