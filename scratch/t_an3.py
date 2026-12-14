import sys, numpy as np
sys.path.insert(0, ".")
from scratch.batch import garment_file
from garmentfit.io import worker
if __name__ == "__main__":
    for i in range(1, 13):
        gid = "G%02d" % i; d, f = garment_file(gid)
        g = worker.call("load_garment", f)
        V = g.verts; H = np.ptp(V[:, 2]); z0 = V[:, 2].min()
        row = []
        for fr in np.arange(0.70, 1.0, 0.02):
            m = np.abs(V[:, 2] - (z0 + fr * H)) < 0.01 * H
            row.append("%.0f/%.0f" % (100*np.ptp(V[m, 0]) / H if m.sum() > 5 else 0, 100*np.ptp(V[m, 1]) / H if m.sum() > 5 else 0))
        print(gid, "skinned=%s" % g.was_skinned, " ".join(row), flush=True)
