# tip_fold.py <Oxx> <out.npy> <t0> <k> (15 Nov): preview of the collar-tip fold on the saved collar-hug fit -> folded GR (npy)
import sys, os, numpy as np; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.library import Library
from garmentfit.core import collar as collar_mod
from garmentfit.pipeline import collar_hug, collar_tip_fold
OFF, out = sys.argv[1], sys.argv[2]; t0, k = float(sys.argv[3]), float(sys.argv[4]); R = "output/capehug/%s_NorthCapeHug" % OFF
body = load_body(Library().files("Officials (O06)")["body"])
fv, ff = load_face("output/faces/%s_face.fbx" % OFF, body)
bix = {n: i for i, n in enumerate(body.bones)}
skin = collar_mod.NeckSkin(fv, ff, body.rest[bix["neck_01"]][:3, 3], body.rest[bix["head"]][:3, 3])
d = np.load(R + "/debug_fit.npz", allow_pickle=True); GR = d["GR"]
G2 = collar_tip_fold(GR, skin, t0, k, kr=float(sys.argv[5]) if len(sys.argv) > 5 else 1.0)

np.save(out, G2)
