# back_look.py <fit dir> <face fbx> <out.png>: close-up of the back collar (back, back_left, back_right) of a saved fit, with the
# triangles the fit removed drawn red
import sys, os, glob, numpy as np, cv2; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.library import Library
from garmentfit.core import collar as collar_mod
from garmentfit.render.render import Renderer, sheet, VIEWS
R, FACE, out = sys.argv[1:4]
d = np.load(R + "/debug_fit.npz", allow_pickle=True); GR, F, keep, uv = d["GR"], d["F"], d["keep"], d["uv"]
body = load_body(str(d["body_path"]))
fv, ff = load_face(FACE, body); bix = {n: i for i, n in enumerate(body.bones)}
tex = glob.glob(R + "/textures/*_D.png"); im = cv2.imread(tex[0]); tex = cv2.cvtColor(cv2.resize(im, (2048, 2048)), cv2.COLOR_BGR2RGB)
red = np.zeros((4, 4, 3), np.uint8); red[:] = (255, 0, 0)
Rn = Renderer((560, 840)); Rn.add(GR, F[keep], uv=uv[keep], image=tex)
rm = ~keep
c = body.rest[bix["neck_01"]][:3, 3]
near = (np.linalg.norm(GR[F].mean(1) - c, axis=1) < 0.15)
if (rm & near).any(): Rn.add(GR, F[rm & near], uv=np.full(((rm & near).sum(), 3, 2), 0.5, np.float32), image=red)
Rn.add(fv, ff)
print("removed near the neck:", int((rm & near).sum()), "of", int(near.sum()))
import numpy.linalg as la; nz = lambda v: tuple(np.array(v) / la.norm(v)); VIEWS["back_high"] = nz((0.0, 1.0, 0.35)); VIEWS["back_l"] = nz((-0.45, 0.85, 0.3)); VIEWS["back_r"] = nz((0.45, 0.85, 0.3))
cv2.imwrite(out, cv2.cvtColor(sheet([Rn.shot(v, center=c + np.array([0, 0, 0.0]), half_h=0.11) for v in ("back_high", "back_l", "back_r")], label="back collar"), cv2.COLOR_RGB2BGR))
