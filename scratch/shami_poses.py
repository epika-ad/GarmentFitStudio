# shami_poses.py <name> <body.fbx> <face.fbx>: the woman's shami (shami/<name>/SK_<name>_Shami.fbx) in rest, nod, turn, tilt -> poses.png
import sys, numpy as np, cv2; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.core import qa
from garmentfit.core.weightrules import remap_to_body, _sparse
from garmentfit.render.render import Renderer, VIEWS
N, BF, FF = sys.argv[1:4]; S = "C:/Users/user/Documents/CharacterFix/work/shami/" + N
body = load_body(BF); fv, ff = load_face(FF, body); FWI, FWV = _sparse(remap_to_body(load_body(FF), body), 8)
sh = load_body(S + "/SK_%s_Shami.fbx" % N); SWI, SWV = _sparse(remap_to_body(sh, body), 8)
Z = np.load(S + "/wrap.npz"); G, F, UV = Z["G"], Z["F"], Z["uv"]
tex = cv2.cvtColor(cv2.imread("C:/Users/user/Documents/CharacterFix/work/shami/shami_D.png"), cv2.COLOR_BGR2RGB)
nz = lambda v: tuple(np.array(v) / np.linalg.norm(v)); VIEWS.update(q3=nz((0.7, -0.7, 0.15)), bk=nz((0, 1, 0.15)))
Rn = Renderer((300, 350)); shots = []
for pn in ["rest"] + list(qa.HEAD_POSES):
    D = np.tile(np.eye(4), (len(body.bones), 1, 1)) if pn == "rest" else qa.fk(body, qa.HEAD_POSES[pn])
    Rn.clear_items(); Rn.add(qa.skin(D, body.verts, body.w_idx, body.w_val), body.faces); Rn.add(qa.skin(D, fv, FWI, FWV), ff); Rn.add(qa.skin(D, G, SWI, SWV), F, uv=UV, image=tex)
    c = np.array([fv[:, 0].mean(), fv[:, 1].mean(), fv[:, 2].max() - 0.13])
    for v in ("q3", "bk"):
        s = Rn.shot(v, center=c, half_h=0.22).copy(); cv2.putText(s, "%s %s" % (N, pn), (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2); shots.append(s)
cv2.imwrite(S + "/poses.png", cv2.cvtColor(np.hstack(shots), cv2.COLOR_RGB2BGR)); print(N, "ok")
