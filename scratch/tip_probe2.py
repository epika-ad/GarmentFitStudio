import sys, os, numpy as np; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.library import Library
from garmentfit.core import collar as collar_mod
from garmentfit.pipeline import collar_hug
OFF = sys.argv[1]; R = "output/capehug/%s_NorthCapeHug" % OFF
body = load_body(Library().files("Officials (O06)")["body"])
fv, ff = load_face("output/faces/%s_face.fbx" % OFF, body)
bix = {n: i for i, n in enumerate(body.bones)}
skin = collar_mod.NeckSkin(fv, ff, body.rest[bix["neck_01"]][:3, 3], body.rest[bix["head"]][:3, 3])
d = np.load(R + "/debug_fit.npz", allow_pickle=True); GR, A = d["GR"], d["aligned"]
print("moved vs aligned (max cm):", 100*np.abs(GR-A).max())
collar_hug(GR, skin, 0.004, 0.015)
collar_hug(A, skin, 0.004, 0.015)
