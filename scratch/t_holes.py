import sys, numpy as np
d = np.load(sys.argv[1]); GR, F, keep, rem = d["GR"], d["F"], d["keep"], d["removed_by_fit"]
c = GR[F].mean(1)
print("tris", len(F), "removed by fit", rem.sum(), "removed later", (~keep & ~rem).sum())
for name, m in (("fit", rem), ("later", ~keep & ~rem)):
    if m.sum():
        z = c[m, 2]; h, e = np.histogram(z, bins=10)
        print(name, " ".join("%.2f:%d" % (e[i], h[i]) for i in range(10)))
        # cluster sizes
        from scipy.cluster.vq import kmeans2
