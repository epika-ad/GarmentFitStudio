import sys, numpy as np
sys.path.insert(0, ".")
from scratch.batch import garment_file
from garmentfit.io import worker
if __name__ == "__main__":
    for gid in sys.argv[1:]:
        d, f = garment_file(gid); g = worker.call("load_garment", f)
        V = g.verts; H = np.ptp(V[:, 2]); z0 = V[:, 2].min()
        for fr in np.arange(0.01, 1.0, 0.04):
            m = np.abs(V[:, 2] - (z0 + fr * H)) < 0.01 * H
            xs = np.sort(V[m, 0]); gp = np.diff(xs)
            print(gid, "%.2f w %.2f d %.2f parts %d maxgap %.3f" % (fr, np.ptp(xs)/H, np.ptp(V[m,1])/H, 1+(gp > 0.015*H).sum(), gp.max()/H if len(gp) else 0))
