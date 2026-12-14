# shami_view.py <colliders npz> <scarf npz> [old scarf fbx] <out.png>: the shami on the head (fit space), front / side / back / 3/4
import sys, numpy as np, cv2; sys.path.insert(0, ".")
from garmentfit.render.render import Renderer, VIEWS
C = np.load(sys.argv[1]); S = np.load(sys.argv[2]); out = sys.argv[-1]
nz = lambda v: tuple(np.array(v) / np.linalg.norm(v)); VIEWS.update(sf=nz((0, -1, 0.15)), ss=nz((1, 0, 0.1)), sb=nz((0, 1, 0.15)), sq=nz((0.7, -0.7, 0.2)))
W = np.zeros((4, 4, 3), np.uint8); W[:] = (235, 232, 222)
Rn = Renderer((380, 440)); rows = []
items = [("new shami", S["V"], S["F"])]
TEXP = __import__("os").environ.get("SHAMI_TEX")
TEX = cv2.cvtColor(cv2.imread(TEXP), cv2.COLOR_BGR2RGB) if TEXP else None
if len(sys.argv) > 4:
    from garmentfit.io.fbx_read import load_garment
    g = load_garment(sys.argv[3]); items.insert(0, ("old shami", g.verts, g.faces))
c = np.array([C["FV"][:, 0].mean(), C["FV"][:, 1].mean(), C["FV"][:, 2].max() - 0.12])
for lab, V, F in items:
    Rn.clear_items(); Rn.add(C["FV"], C["FT"]); Rn.add(C["BV"], C["BT"]); Rn.add(V, F, uv=(S["UV"].astype(np.float32) if (TEX is not None and lab == "new shami") else np.full((len(F), 3, 2), 0.5, np.float32)), image=(TEX if (TEX is not None and lab == "new shami") else W))
    row = np.hstack([Rn.shot(v, center=c, half_h=0.2) for v in ("sf", "ss", "sb", "sq")]); cv2.putText(row, lab, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2); rows.append(row)
cv2.imwrite(out, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
