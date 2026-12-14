# back_cmp.py <out.png> <label:fitdir:face.npy>...: back-of-neck close-ups (rest pose) of several fit + tucked-face versions, one row each
import sys, glob, numpy as np, cv2; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.render.render import Renderer, sheet, VIEWS
nz = lambda v: tuple(np.array(v) / np.linalg.norm(v)); VIEWS["bk"] = nz((0, 1, 0.2)); VIEWS["bkl"] = nz((-0.5, 0.85, 0.2)); VIEWS["bkr"] = nz((0.5, 0.85, 0.2)); VIEWS["fr"] = nz((0, -1, 0.1)); VIEWS["frl"] = nz((-0.5, -0.85, 0.1)); VIEWS["frr"] = nz((0.5, -0.85, 0.1)); import os; VS = os.environ.get("VS", "bk,bkl,bkr").split(",")
rows = []; Rn = None
for arg in sys.argv[2:]:
    lab, R, fn = arg.split("|")
    d = np.load(R + "/debug_fit.npz", allow_pickle=True); G, F, keep, uv = d["GR"], d["F"], d["keep"], d["uv"]
    body = load_body(str(d["body_path"])); bix = {n: i for i, n in enumerate(body.bones)}
    fv0, ff = load_face(os.environ.get("FACEIN", "input/newpeople/N_Malo_51_face.fbx"), body); fv = np.load(fn) if fn != "-" else fv0
    tex = glob.glob(R + "/textures/*_D.png"); im = cv2.imread(tex[0]); tex = cv2.cvtColor(cv2.resize(im, (2048, 2048)), cv2.COLOR_BGR2RGB)
    if Rn is None: Rn = Renderer((560, 560))
    Rn.clear_items(); Rn.add(G, F[keep], uv=uv[keep], image=tex); Rn.add(fv, ff)
    c = body.rest[bix["neck_01"]][:3, 3] + np.array([0, 0, float(os.environ.get("CZ", "0.03"))])
    rows.append(sheet([Rn.shot(v, center=c, half_h=float(os.environ.get("HH", "0.09"))) for v in VS], label=lab))
cv2.imwrite(sys.argv[1], cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
