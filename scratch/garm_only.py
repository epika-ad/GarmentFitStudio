import sys, os, glob, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png, load_texture
    tiles = []
    for d in sys.argv[2:]:
        z = np.load(os.path.join(d, "debug_fit.npz")); G = z["GR"]; F = z["F"][z["keep"]]; uv = z["uv"][z["keep"]]
        img = load_texture(sorted(glob.glob(os.path.join(d, "textures", "*_D.png")))[0])
        R = get_renderer(); R.clear_items(); R.add(G, F, uv=uv, image=img)
        tiles += [R.shot(v, center=np.array([0, 0, 1.35]), half_h=0.25) for v in ("back", "back_left" if False else "threequarter")]
    save_png(sys.argv[1], sheet(tiles, label="garment only"))
