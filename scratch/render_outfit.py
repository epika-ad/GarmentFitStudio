import sys, numpy as np, cv2
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.pipeline import get_renderer
from garmentfit.render.render import sheet
if __name__ == "__main__":
    body, outfit, png = sys.argv[1], sys.argv[2], sys.argv[3]
    b = worker.call("load_body", body); g = worker.call("load_body", outfit)
    R = get_renderer(); R.clear_items(); R.add(b.verts, b.faces)
    cols = [(40, 40, 50), (230, 230, 230), (120, 120, 140), (90, 90, 100), (25, 25, 35), (60, 50, 40), (60, 50, 40), (60, 50, 40), (60, 50, 40), (60, 50, 40)]
    for k in range(len(g.material_names)):
        m = g.mat == k
        if m.any():
            img = np.full((4, 4, 3), cols[k % len(cols)], np.uint8); R.add(g.verts, g.faces[m], uv=np.zeros((m.sum(), 3, 2), np.float32), image=img)
    shots = [R.shot(v) for v in ("front", "side", "back", "threequarter")]
    cv2.imwrite(png, cv2.cvtColor(sheet(shots, label=outfit.split("/")[-1]), cv2.COLOR_RGB2BGR))
