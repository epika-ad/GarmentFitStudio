"""crowd_sheet.py <crowd dir> <out png>: each unique crowd mesh, textured, full body front + face close-up."""
import sys, os, glob, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png, load_texture
    d, out = sys.argv[1:3]; tiles = []; R = get_renderer()
    for f in sorted(glob.glob(os.path.join(d, "*.fbx"))):
        nm = os.path.splitext(os.path.basename(f))[0]; g = worker.call("load_garment", f); V = g.verts
        R.clear_items()
        for k in np.unique(g.mat):
            tp = os.path.join(d, "%s_slot%d.png" % (nm, k)); Fk = g.faces[g.mat == k]
            if os.path.isfile(tp): R.add(V, Fk, uv=g.uv[g.mat == k], image=load_texture(tp))
            else: R.add(V, Fk, color=(0.6, 0.6, 0.6))
        H = np.ptp(V[:, 2]); c = V.mean(0); top = V[:, 2].max()
        tiles.append(R.shot("front", center=np.array([c[0], c[1], V[:, 2].min() + H / 2]), half_h=H * 0.55))
        tiles.append(R.shot("front", center=np.array([c[0], c[1], top - H * 0.07]), half_h=H * 0.075))
        print(nm, "height %.2f" % H, flush=True)
    save_png(out, sheet(tiles, label="crowd originals (body / face) in name order"))
