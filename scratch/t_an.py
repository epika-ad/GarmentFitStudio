import sys, glob, pickle, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.core.decimate import decimate
if __name__ == "__main__":
    for gid in sys.argv[1:]:
        d = glob.glob("testdata/unpacked/%s*" % gid)[0]
        f = sorted([x for x in glob.glob(d + "/**/*.fbx", recursive=True) if "Animation" not in x], key=lambda x: ("Character_output" not in x, len(x)))[0]
        g = worker.call("load_garment", f)
        V = g.verts; z0, z1 = V[:, 2].min(), V[:, 2].max(); H = z1 - z0; W = np.ptp(V[:, 0])
        rows = []
        for fr in (0.03, 0.12, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9):
            m = np.abs(V[:, 2] - (z0 + fr * H)) < 0.02 * H; xs = np.sort(V[m, 0]); gaps = np.diff(xs)
            rows.append("%.2f:w%.2f p%d d%.2f" % (fr, np.ptp(xs) / H, 1 + int((gaps > 0.04 * H).sum()), np.ptp(V[m, 1]) / H))
        print(gid, "H/W %.2f" % (H / W), " | ".join(rows), "skinned", g.was_skinned)
