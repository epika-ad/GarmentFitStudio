# neck_profile.py <out.png> <C> <fitdir> <label:face.npy|->...: side views of the neck skin (no clothes) in the Unreal idle: original face vs
# the tucked face(s) now in Unreal, so a wavy / pinched neck line shows clearly
import sys, numpy as np, cv2; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.core import qa, uepose
from garmentfit.core.weightrules import remap_to_body, _sparse
from garmentfit.render.render import Renderer, sheet, VIEWS
out, C, R = sys.argv[1:4]
d = np.load(R + "/debug_fit.npz", allow_pickle=True); body = load_body(str(d["body_path"])); bix = {n: i for i, n in enumerate(body.bones)}
FF = "input/newpeople/%s_face.fbx" % C; fb = load_body(FF); fv0, ff = load_face(FF, body); FWI, FWV = _sparse(remap_to_body(fb, body), 8)
D = uepose.load("output/pilot/idle_%s.json" % C, body)[0]
nz = lambda v: tuple(np.array(v) / np.linalg.norm(v)); VIEWS["sideL"] = nz((1, 0, 0)); VIEWS["sideR"] = nz((-1, 0, 0)); VIEWS["q"] = nz((0.7, -0.7, 0))
Rn = Renderer((420, 560)); shots = []
for arg in sys.argv[4:]:
    lab, fn = arg.split("|"); fv = fv0 if fn == "-" else np.load(fn)
    Fq = qa.skin(D, fv, FWI, FWV); Rn.clear_items(); Rn.add(Fq, ff)
    n1 = (D[bix["neck_01"]] @ body.rest[bix["neck_01"]])[:3, 3]
    for v in ("sideL", "q"):
        s = Rn.shot(v, center=n1 + np.array([0, 0, 0.06]), half_h=0.13).copy(); cv2.putText(s, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2); shots.append(s)
cv2.imwrite(out, cv2.cvtColor(np.hstack(shots), cv2.COLOR_RGB2BGR))
