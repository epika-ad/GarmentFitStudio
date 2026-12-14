import sys, os, glob, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png, load_texture
    from garmentfit.io import worker
    from garmentfit.core import qa
    out = sys.argv[1]; runs = sys.argv[2:]; body = worker.call("load_body", sys.argv[2] if False else os.environ["BODY"])
    tiles = []
    for d in runs:
        z = np.load(os.path.join(d, "debug_fit.npz")); GR, F, keep, uv = z["GR"], z["F"], z["keep"], z["uv"]
        img = load_texture(sorted(glob.glob(os.path.join(d, "textures", "*_D.png")))[0])
        hid = os.path.join(d, os.path.basename(d) + "_body_hidden.fbx")
        R = get_renderer(); R.clear_items()
        hb = worker.call("load_body", hid) if os.path.isfile(hid) else body
        R.add(hb.verts, hb.faces, color=(0.74, 0.56, 0.45)); R.add(GR, F[keep], uv=uv[keep], image=img)
        if os.environ.get('FACE'):
            fv, ff = worker.call('load_face', os.environ['FACE'], body); R.add(fv, ff, color=(0.74, 0.56, 0.45))
        c = np.array([0, 0, 1.45])
        tiles += [R.shot(v, center=c, half_h=0.22) for v in ("front", "front_left", "side", "back")]
        Dm = qa.fk(body, qa.POSES["arms_down"]); R.clear_items()
        from garmentfit.ops.checks import remap_weights; hwi, hwv, _ = remap_weights(hb, body)
        R.add(qa.skin(Dm, hb.verts, hwi, hwv), hb.faces, color=(0.74, 0.56, 0.45)); R.add(qa.skin(Dm, GR, z["TI"], z["TW"]), F[keep], uv=uv[keep], image=img)
        tiles += [R.shot("front"), R.shot("side")]
    save_png(out, sheet(tiles, label=" | ".join(os.path.basename(r) for r in runs)))
