import sys, glob, numpy as np, cv2
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.pipeline import get_renderer
from garmentfit.render.render import sheet
if __name__ == "__main__":
    O = "C:/Users/user/Documents/CharacterFix/work/oldslim/"; N = "C:/Users/user/Documents/CharacterFix/work/newism/full/"
    R = get_renderer(); shots = []
    for body, clothes in ((N + "full_body.fbx", sorted(glob.glob(N + "cl_*.fbx"))), (O + "old_body_full.fbx", sorted(glob.glob(O + "newclothes/*_OldIsmail.fbx")))):
        b = worker.call("load_body", body); R.clear_items(); R.add(b.verts, b.faces)
        for c in clothes:
            g = worker.call("load_body", c); keep = np.array([("Hide" not in g.material_names[k]) for k in g.mat]); R.add(g.verts, g.faces[keep])
        for v in ("front", "side", "back"): shots.append(R.shot(v))
    img = sheet(shots, label="new Ismail in his clothes (left 3) | old Ismail in the same clothes, transferred (right 3)")
    cv2.imwrite("C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad/transfer.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
