# idle_cmp.py <fit dir A> <fit dir B> <out.png>: both fits skinned into the Unreal idle (output/pilot/o10_pose.json), front / back / side
import sys, glob, numpy as np, cv2; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body
from garmentfit.core import qa, uepose
from garmentfit.render.render import Renderer, sheet
shots = []; Rn = None
for R in sys.argv[1:3]:
    d = np.load(R + "/debug_fit.npz", allow_pickle=True); G, F, keep, uv, TI, TW = d["GR"], d["F"], d["keep"], d["uv"], d["TI"], d["TW"]
    body = load_body(str(d["body_path"])); D = uepose.load("output/pilot/o10_pose.json", body)[0]
    Gq = qa.skin(D, G, TI, TW)
    tex = glob.glob(R + "/textures/*_D.png"); im = cv2.imread(tex[0]); tex = cv2.cvtColor(cv2.resize(im, (2048, 2048)), cv2.COLOR_BGR2RGB)
    if Rn is None: Rn = Renderer((560, 840))
    Rn.clear_items(); Rn.add(Gq, F[keep], uv=uv[keep], image=tex)
    c = Gq[F[keep]].reshape(-1, 3).mean(0); c[2] = float(__import__("os").environ.get("CZ", "0.95"))
    shots += [Rn.shot(v, center=c, half_h=float(__import__("os").environ.get("HH", "0.45"))) for v in ("front", "back", "side")]
cv2.imwrite(sys.argv[3], cv2.cvtColor(sheet(shots, label="idle: now / arm fix"), cv2.COLOR_RGB2BGR))
