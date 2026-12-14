import sys, os, glob, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.core import qa, uepose
    from garmentfit.core.weightrules import remap_to_body, _sparse
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png, load_texture, remap_weights
    run, pose, out = sys.argv[1:4]; VIEWS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["front", "side", "back", "threequarter"]
    f = Library().files("Officials (O06)"); body = worker.call("load_body", f["body"]); fv, ff = worker.call("load_face", f["face"], body)
    fb = worker.call("load_body", f["face"]); FWI, FWV = _sparse(remap_to_body(fb, body), 8)
    hb = worker.call("load_body", glob.glob(os.path.join(run, "*_body_hidden.fbx"))[0]); hwi, hwv, _ = remap_weights(hb, body)
    Dm, info = uepose.load(pose, body)
    z = np.load(os.path.join(run, "debug_fit.npz")); G = z["GR"]; F = z["F"][z["keep"]]; uv = z["uv"][z["keep"]]
    img = load_texture(sorted(glob.glob(os.path.join(run, "textures", "*_D.png")))[0])
    R = get_renderer(); tiles = []
    bix = {n: i for i, n in enumerate(body.bones)}
    for tag, D in (("rest", np.tile(np.eye(4), (len(body.bones), 1, 1))), ("idle", Dm)):
        R.clear_items()
        R.add(qa.skin(D, hb.verts, hwi, hwv), hb.faces, color=(0.74, 0.56, 0.45))
        R.add(qa.skin(D, fv, FWI, FWV), ff, color=(0.74, 0.56, 0.45))
        R.add(qa.skin(D, G, z["TI"], z["TW"]), F, uv=uv, image=img)
        c = (D[bix["neck_01"]] @ np.r_[body.rest[bix["neck_01"]][:3, 3], 1])[:3] + np.array([0, 0, 0.03])
        tiles += [R.shot(v, center=c + np.array([0, 0, -0.02]), half_h=0.07) for v in VIEWS]
    save_png(out, sheet(tiles, label="neck: rest (top 4) / Unreal idle (bottom 4)"))
