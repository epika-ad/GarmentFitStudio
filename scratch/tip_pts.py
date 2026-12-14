import sys, os, numpy as np; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.library import Library
from garmentfit.core import collar as collar_mod
OFF = sys.argv[1]; R = "output/capehug/%s_NorthCapeHug" % OFF
body = load_body(Library().files("Officials (O06)")["body"])
fv, ff = load_face("output/faces/%s_face.fbx" % OFF, body)
bix = {n: i for i, n in enumerate(body.bones)}
skin = collar_mod.NeckSkin(fv, ff, body.rest[bix["neck_01"]][:3, 3], body.rest[bix["head"]][:3, 3])
d = np.load(R + "/debug_fit.npz", allow_pickle=True); GR, F, keep = d["GR"], d["F"], d["keep"]
used = np.zeros(len(GR), bool); used[F[keep].ravel()] = True
t, r, a = skin.cyl(GR); SK = skin.radius(t, a); gap = r - SK
rel = np.degrees((a - skin.chin + np.pi) % (2 * np.pi) - np.pi)
for side, sg in (("left(+)", 1), ("right(-)", -1)):
    m = used & (sg * rel > 25) & (sg * rel < 140) & (gap < 0.12) & (t > 0.0)
    print(side)
    for tt in np.arange(0.065, 0.0, -0.005):
        mm = m & (np.abs(t - tt) < 0.0025)
        if mm.any():
            print("  t %4.1f: n %3d  gap %5.1f..%5.1f cm  angle %4.0f..%4.0f" % (100*tt, mm.sum(), 100*gap[mm].min(), 100*gap[mm].max(), np.abs(rel[mm]).min(), np.abs(rel[mm]).max()))
