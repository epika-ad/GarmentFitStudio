"""nape_view.py <face fbx> <tucked face npy> <fit run> <hat dir or -> <out png>: back of the neck, close, rest pose (garment textured)."""
import sys, os, glob, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png, load_texture
    ff, tf, run, hd, out = sys.argv[1:6]; body = worker.call("load_body", os.environ.get("BODYF") or Library().files("Officials (O06)")["body"])
    _, fF = worker.call("load_face", ff, body); fv = np.load(tf); z = np.load(os.path.join(run, "debug_fit.npz"))
    R = get_renderer(); R.clear_items(); R.add(fv, fF, color=(0.78, 0.62, 0.52))
    R.add(z["GR"], z["F"][z["keep"]], uv=z["uv"][z["keep"]], image=load_texture(sorted(glob.glob(os.path.join(run, "textures", "*_D.png")))[0]))
    if hd != "-" and os.path.isfile(os.path.join(hd, "wrap.npz")):
        h = np.load(os.path.join(hd, "wrap.npz")); R.add(h["G"], h["F"], color=(0.9, 0.9, 0.88))
    nk = body.rest[body.bones.index("neck_01")][:3, 3]; c = np.array([nk[0], nk[1], fv[:, 2].max() - 0.20])
    save_png(out, sheet([R.shot(v, center=c, half_h=0.09) for v in ("back", "side", "front_left")], label=os.path.basename(out)))
