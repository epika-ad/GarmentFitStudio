# front_mask.py <C> <jacketmask.npy> <out.npy> <maxdeg>: allowed-to-move = jacket, plus shirt cloth in the FRONT half of the neck
# (less than maxdeg from the chin direction): the open shirt collar there can move off the skin; its back stays where it was
import sys, numpy as np; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.core import collar as collar_mod
C, jm, out, mx = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
d = np.load("output/newpeople/%s_Tripo/debug_fit.npz" % C, allow_pickle=True); G = d["GR"]
body = load_body(str(d["body_path"])); bix = {n: i for i, n in enumerate(body.bones)}
fv, ff = load_face("input/newpeople/%s_face.fbx" % C, body)
skin = collar_mod.NeckSkin(fv, ff, body.rest[bix["neck_01"]][:3, 3], body.rest[bix["head"]][:3, 3])
t, r, a = skin.cyl(G); rel = np.abs(np.degrees((a - skin.chin + np.pi) % (2 * np.pi) - np.pi))
J = np.load(jm); M = J | (rel < mx); np.save(out, M); print("allowed: jacket %d + front shirt %d" % (J.sum(), (M & ~J).sum()))
