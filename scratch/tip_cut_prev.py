# tip_cut_prev.py <Oxx> <out.png> <tcut>: preview the collar-tip cut on the saved collar-hug fit (neck close-up, 3 views)
import sys, os, numpy as np, cv2; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.library import Library
from garmentfit.core import collar as collar_mod
from garmentfit.pipeline import collar_tip_cut, collar_tip_shrink
from garmentfit.render.render import Renderer, sheet
OFF, out, tc = sys.argv[1], sys.argv[2], float(sys.argv[3]); VIEWS_ = (sys.argv[4] if len(sys.argv) > 4 else "front,front_left,side").split(","); R = "output/capehug/%s_NorthCapeHug" % OFF
body = load_body(Library().files("Officials (O06)")["body"])
fv, ff = load_face("output/faces/%s_face.fbx" % OFF, body)
bix = {n: i for i, n in enumerate(body.bones)}
skin = collar_mod.NeckSkin(fv, ff, body.rest[bix["neck_01"]][:3, 3], body.rest[bix["head"]][:3, 3])
d = np.load(R + "/debug_fit.npz", allow_pickle=True); GR, F, keep, uv = d["GR"], d["F"], d["keep"], d["uv"]
G2 = collar_tip_shrink(GR, F, keep, skin, tc, s=float(os.environ.get("SHR", "0.15"))); k2 = keep
im = cv2.imread(R + "/textures/%s_NorthCapeHug_D.png" % OFF); tex = cv2.cvtColor(cv2.resize(im, (2048, 2048)), cv2.COLOR_BGR2RGB)
shots = []
for kk, GG in ((keep, GR), (k2, G2)):
    Rn = Renderer((560, 840)) if not shots else Rn
    Rn.clear_items(); Rn.add(GG, F[kk], uv=uv[kk], image=tex); Rn.add(skin.mesh.vertices, skin.mesh.faces)
    c = body.rest[bix["neck_01"]][:3, 3] + skin.ax * 0.05
    shots += [Rn.shot(v, center=c, half_h=float(os.environ.get("HH", "0.09"))) for v in VIEWS_]
cv2.imwrite(out, cv2.cvtColor(sheet(shots, label=OFF + " now / cut"), cv2.COLOR_RGB2BGR))
