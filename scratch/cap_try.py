import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.core.wrapfit import fit_cap
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png
    body = worker.call("load_body", Library().files("Officials (O06)")["body"]); fv, ff = worker.call("load_face", sys.argv[2], body)
    g = worker.call("load_garment", sys.argv[1]); bix = {n: i for i, n in enumerate(body.bones)}; hj = body.rest[bix["head"]][:3, 3]
    print("cap source: %d verts size cm %s mats %s" % (len(g.verts), np.round(100 * np.ptp(g.verts, 0), 1), g.material_names))
    G, info = fit_cap(g.verts, g.faces, fv, hj)
    np.savez(sys.argv[3] + ".npz", G=G, F=g.faces, uv=g.uv, mat=g.mat, names=np.array(g.material_names))
    R = get_renderer(); R.clear_items(); R.add(fv, ff, color=(0.74, 0.56, 0.45)); R.add(G, g.faces, color=(0.92, 0.91, 0.86))
    save_png(sys.argv[3] + ".png", sheet([R.shot(v, center=np.array([0, 0, hj[2] + 0.05]), half_h=0.16) for v in ("front", "front_left", "side", "back")], label=str(info)))
