import sys, os, glob, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png, load_texture
    d, out = sys.argv[1:3]; R = get_renderer(); tiles = []
    for f in sorted(glob.glob(os.path.join(d, "*", "*.fbx"))):
        g = worker.call("load_garment", f); V = g.verts; R.clear_items()
        tex = g.textures.get("diffuse")
        R.add(V, g.faces, uv=g.uv, image=load_texture(tex)) if tex else R.add(V, g.faces, color=(.6,.6,.6))
        H = np.ptp(V[:, 2]); c = V.mean(0); tiles.append(R.shot("front", center=np.array([c[0], c[1], V[:, 2].min() + H / 2]), half_h=H * 0.55))
        print(os.path.basename(os.path.dirname(f))[:8], "height %.2f" % H, flush=True)
    save_png(out, sheet(tiles, label="new tripo (name order)"))
