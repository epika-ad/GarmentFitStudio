"""zoom_parts.py <run dir> <out png> [face fbx]: garment + hidden body of a fit, rest pose and the Unreal idle, zoomed on wrists and heels
(front and back), so shards / torn edges are seen before Unreal."""
import sys, os, glob, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.core import qa, uepose
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png, load_texture, remap_weights
    run, out = sys.argv[1:3]
    body = worker.call("load_body", os.environ.get("BODYF") or Library().files("Officials (O06)")["body"])
    hb = worker.call("load_body", glob.glob(os.path.join(run, "*_body_hidden.fbx"))[0]); hwi, hwv, _ = remap_weights(hb, body)
    z = np.load(os.path.join(run, "debug_fit.npz")); G = z["GR"]; F = z["F"][z["keep"]]; uv = z["uv"][z["keep"]]
    img = load_texture(sorted(glob.glob(os.path.join(run, "textures", "*_D.png")))[0])
    bix = {n: i for i, n in enumerate(body.bones)}; R = get_renderer(); tiles = []
    poses = [("rest", np.tile(np.eye(4), (len(body.bones), 1, 1)))]
    if os.path.isfile("output/pilot/o10_pose.json"): poses.append(("idle", uepose.load("output/pilot/o10_pose.json", body)[0]))
    for tag, D in poses:
        R.clear_items(); R.add(qa.skin(D, hb.verts, hwi, hwv), hb.faces, color=(0.74, 0.56, 0.45)); R.add(qa.skin(D, G, z["TI"], z["TW"]), F, uv=uv, image=img)
        for bone, views in (("hand_r", ("back", "side")), ("foot_l", ("back", "front_left"))):
            c = (D[bix[bone]] @ np.r_[body.rest[bix[bone]][:3, 3], 1])[:3]
            tiles += [R.shot(v, center=c, half_h=0.12) for v in views]
    save_png(out, sheet(tiles, label="wrists / heels: rest (top) / idle (bottom)"))
