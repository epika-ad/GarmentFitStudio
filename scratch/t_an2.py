import sys, numpy as np
sys.path.insert(0, ".")
from scratch.batch import garment_file
from garmentfit.io import worker
from garmentfit.pipeline import analyse
if __name__ == "__main__":
    for i in range(1, 13):
        gid = "G%02d" % i; d, f = garment_file(gid)
        g = worker.call("load_garment", f)
        V = g.verts; H = np.ptp(V[:, 2]); z0 = V[:, 2].min()
        info = analyse(V, g.faces, None); info.pop("aspect")
        row = []
        for fr in (0.03, 0.12, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97):
            m = np.abs(V[:, 2] - (z0 + fr * H)) < 0.02 * H
            xs = np.sort(V[m, 0]); gaps = np.diff(xs) if len(xs) > 1 else np.zeros(0)
            row.append("%.2f:%d/%.2f" % (fr, 1 + (gaps > 0.04 * H).sum(), np.ptp(xs) / H if len(xs) else 0))
        print(gid, d.split("\\")[-1][:28], info, "H=%.2f W/H=%.2f" % (H, np.ptp(V[:, 0]) / H)); print("   ", " ".join(row), flush=True)
