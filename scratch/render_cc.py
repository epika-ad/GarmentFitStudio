import sys, numpy as np, cv2
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.pipeline import get_renderer
from garmentfit.render.render import sheet
if __name__ == "__main__":
    cc = worker.call("load_body", sys.argv[1]); R = get_renderer(); R.clear_items()
    for k, n in enumerate(cc.material_names):
        m = cc.mat == k
        if not m.any(): continue
        col = (200, 160, 130) if "Skin" in n else {"FS_Shirt": (230, 230, 230), "FS_Tie": (120, 120, 140), "FS_waistcoat": (90, 90, 100)}.get(n, (40, 40, 50))
        R.add(cc.verts, cc.faces[m], uv=np.zeros((m.sum(), 3, 2), np.float32), image=np.full((4, 4, 3), col, np.uint8))
    cv2.imwrite(sys.argv[2], cv2.cvtColor(sheet([R.shot(v) for v in ("front", "side", "back", "threequarter")], label="original"), cv2.COLOR_RGB2BGR))
