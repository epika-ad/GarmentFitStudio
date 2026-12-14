# tip_show.py <Oxx> <out.png> <tmin> <gapmin> <amin> <amax>: highlight candidate collar-tip faces (render them untextured)
import sys, os, numpy as np, cv2; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.library import Library
from garmentfit.core import collar as collar_mod
from garmentfit.render.render import Renderer, sheet
OFF, out = sys.argv[1], sys.argv[2]; tmin, gmin, amin, amax = map(float, sys.argv[3:7]); gmx, tmx = (float(sys.argv[7]), float(sys.argv[8])) if len(sys.argv) > 8 else (0.06, 1.0); R = "output/capehug/%s_NorthCapeHug" % OFF
body = load_body(Library().files("Officials (O06)")["body"])
fv, ff = load_face("output/faces/%s_face.fbx" % OFF, body)
bix = {n: i for i, n in enumerate(body.bones)}
skin = collar_mod.NeckSkin(fv, ff, body.rest[bix["neck_01"]][:3, 3], body.rest[bix["head"]][:3, 3])
d = np.load(R + "/debug_fit.npz", allow_pickle=True); GR, F, keep, uv = d["GR"], d["F"], d["keep"], d["uv"]
t, r, a = skin.cyl(GR); SK = skin.radius(t, a); gap = r - SK
rel = np.abs(np.degrees((a - skin.chin + np.pi) % (2 * np.pi) - np.pi))
cand = (t > tmin) & (t < tmx) & (gap > gmin) & (gap < gmx) & (rel > amin) & (rel < amax)
tf = keep & cand[F].all(1)
print("candidate points %d, faces %d" % (cand.sum(), tf.sum()))
im = cv2.imread(R + "/textures/%s_NorthCapeHug_D.png" % OFF); tex = cv2.cvtColor(cv2.resize(im, (2048, 2048)), cv2.COLOR_BGR2RGB)
red = np.zeros((4, 4, 3), np.uint8); red[:] = (255, 0, 0)
Rn = Renderer((560, 840)); Rn.add(GR, F[keep & ~tf], uv=uv[keep & ~tf], image=tex)
if tf.any(): Rn.add(GR, F[tf], uv=np.full((tf.sum(), 3, 2), 0.5, np.float32), image=red)
Rn.add(skin.mesh.vertices, skin.mesh.faces)
c = body.rest[bix["neck_01"]][:3, 3] + skin.ax * 0.04
cv2.imwrite(out, cv2.cvtColor(sheet([Rn.shot(v, center=c, half_h=0.10) for v in ("front", "front_left", "side")], label=OFF), cv2.COLOR_RGB2BGR))
