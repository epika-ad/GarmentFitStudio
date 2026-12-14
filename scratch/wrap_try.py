import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.core.wrapfit import fit_wrap
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png, load_texture
    import os; f = Library().files("Officials (O06)"); body = worker.call("load_body", os.environ.get("BODYF") or f["body"]); fv, ff = worker.call("load_face", sys.argv[2] if len(sys.argv) > 2 else f["face"], body)
    g = worker.call("load_garment", os.environ.get("WRAPF") or "input/scarves_1111/beige scarf/beige_scarf_3d_model.fbx")
    bix = {n: i for i, n in enumerate(body.bones)}
    G, info = fit_wrap(g.verts, g.faces, fv, body.rest[bix["head"]][:3, 3])
    np.savez(sys.argv[1] + ".npz", G=G, F=g.faces, uv=g.uv)
    R = get_renderer(); R.clear_items(); img = load_texture(g.textures.get("diffuse"))
    R.add(fv, ff, color=(0.74, 0.56, 0.45)); R.add(G, g.faces, uv=g.uv, image=img)
    c = np.array([0, 0, 1.58])
    save_png(sys.argv[1] + ".png", sheet([R.shot(v, center=c, half_h=0.22) for v in ("front", "front_left", "side", "back")], label=str(info)))
