import sys, os, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png
    d, out = sys.argv[1], sys.argv[2]; names = sys.argv[3:]; R = get_renderer(); tiles = []
    for n in names:
        g = worker.call("load_garment", os.path.join(d, n + ".fbx")); U = np.loadtxt(os.path.join(d, n, "head_skin_ue.txt")); S = np.c_[U[:, 0], -U[:, 1], U[:, 2]] / 100
        from scipy.spatial import cKDTree
        dd, _ = cKDTree(S).query(g.verts); sk = dd < 1e-4; fs = sk[g.faces].all(1)
        R.clear_items(); R.add(g.verts, g.faces[~fs], color=(0.35, 0.35, 0.4)); R.add(g.verts, g.faces[fs], color=(0.95, 0.55, 0.45))
        c = S.mean(0); tiles += [R.shot(v, center=c, half_h=0.13) for v in ("front", "side")]
    save_png(out, sheet(tiles, label="head skin picked (orange) = conform target"))
