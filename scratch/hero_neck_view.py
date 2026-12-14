# hero_neck_view.py <input dir> <name> <run dir> <tucked face npy or -> <out png>: neck close-ups (tucked face + outfit, flat colour
# per material) and full front/back, for the 14 Nov hero refit. Skin = beige, cloth = one shade per material slot.
import sys, numpy as np, cv2
sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    I, C, run, tucked, out = sys.argv[1:6]
    body = worker.call("load_body", "%s/%s_body.fbx" % (I, C)); fv, ff = worker.call("load_face", "%s/%s_face.fbx" % (I, C), body)
    if tucked != "-": fv = np.load(tucked)
    import os
    n = os.path.basename(run.rstrip("/"))
    bh = worker.call("load_body", "%s/%s_body_hidden.fbx" % (run, n)); g = worker.call("load_body", "%s/%s.fbx" % (run, n))
    R = get_renderer(); R.clear_items()
    skin = np.full((4, 4, 3), (205, 160, 135), np.uint8)
    R.add(fv, ff, uv=np.zeros((len(ff), 3, 2), np.float32), image=skin)
    R.add(bh.verts, bh.faces, uv=np.zeros((len(bh.faces), 3, 2), np.float32), image=skin)
    cols = [(70, 70, 95), (235, 235, 235), (150, 60, 60), (60, 90, 60), (35, 35, 45), (90, 70, 50), (110, 85, 60), (80, 60, 40), (60, 45, 30), (100, 80, 55)]
    for k in range(max(1, len(g.material_names))):
        m = (np.asarray(g.mat) == k) if len(g.material_names) else np.ones(len(g.faces), bool)
        if m.any():
            img = np.full((4, 4, 3), cols[k % len(cols)], np.uint8); R.add(g.verts, g.faces[m], uv=np.zeros((m.sum(), 3, 2), np.float32), image=img)
    c = body.rest[body.bones.index("neck_01")][:3, 3] + np.array([0, 0, -0.02])
    top = [R.shot(v, center=c, half_h=0.13) for v in ("front", "front_left", "side", "back")]
    full = [R.shot(v) for v in ("front", "side", "back", "threequarter")]
    a = sheet(top, label=C + " neck (tucked face)"); b = sheet(full, label=C + " full")
    w = max(a.shape[1], b.shape[1])
    pad = lambda x: np.pad(x, ((0, 0), (0, w - x.shape[1]), (0, 0)))
    cv2.imwrite(out, cv2.cvtColor(np.vstack([pad(a), pad(b)]), cv2.COLOR_RGB2BGR))
