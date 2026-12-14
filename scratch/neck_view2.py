import sys, glob, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png, load_texture
    C, run, out = sys.argv[1:4]
    body = worker.call("load_body", "input/newpeople/%s_body.fbx" % C); fv, ff = worker.call("load_face", "input/newpeople/%s_face.fbx" % C, body)
    z = np.load(run + "/debug_fit.npz"); R = get_renderer(); R.clear_items(); R.add(fv, ff, color=(0.8, 0.64, 0.54))
    import cv2, os
    tp = sorted(glob.glob(run + "/textures/*_D.png"))[0]; im = cv2.imread(tp, cv2.IMREAD_UNCHANGED)
    if im.shape[2] == 4: im[im[..., 3] < 128, :3] = (255, 0, 255); tp2 = tp.replace(".png", "_preview.png"); cv2.imwrite(tp2, im[..., :3]); tp = tp2
    R.add(z["GR"], z["F"][z["keep"]], uv=z["uv"][z["keep"]], image=load_texture(tp))
    c = body.rest[body.bones.index("neck_01")][:3, 3] + np.array([0, 0, -0.02])
    save_png(out, sheet([R.shot(v, center=c, half_h=0.12) for v in ("front", "front_left", "side", "back")], label=C + " neck"))
