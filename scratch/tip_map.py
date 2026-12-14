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
print("rows: t (cm above neck_01); cols: angle from chin (deg); cell: min gap (mm) of cloth within 6 cm of the skin, '.' none")
angs = list(range(-120, 121, 10))
print("      " + "".join("%5d" % x for x in angs))
for tt in np.arange(0.07, -0.02, -0.005):
    row = "%5.1f " % (100 * tt)
    for x in angs:
        m = used & (np.abs(t - tt) < 0.0025) & (rel >= x - 5) & (rel < x + 5) & (gap < 0.06)
        row += "%5s" % ("%d" % round(1000 * gap[m].min()) if m.any() else ".")
    print(row)
