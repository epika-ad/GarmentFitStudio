"""scarf_view.py <body fbx> <face fbx> <fit run> <scarf dir> <out png>: face + body + outfit + scarf, front / 3-4 / side / back, close."""
import sys, os, glob, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png, load_texture
    bf, ff, run, sd, out = sys.argv[1:6]
    body = worker.call("load_body", bf); fv, ffc = worker.call("load_face", ff, body)
    if os.environ.get("TUCKED") and os.path.isfile(os.environ["TUCKED"]): fv = np.load(os.environ["TUCKED"])   # the face as it is in the game (neck tucked)
    z = np.load(os.path.join(run, "debug_fit.npz")); s = np.load(os.path.join(sd, "wrap.npz"))
    R = get_renderer(); R.clear_items()
    R.add(fv, ffc, color=(0.80, 0.64, 0.54))
    if "uv" in z.files and glob.glob(os.path.join(run, "textures", "*_D.png")): R.add(z["GR"], z["F"][z["keep"]], uv=z["uv"][z["keep"]], image=load_texture(sorted(glob.glob(os.path.join(run, "textures", "*_D.png")))[0]))
    else: R.add(z["GR"], z["F"][z["keep"]], color=(0.55, 0.2, 0.2))
    R.add(s["G"], s["F"], uv=s["uv"], image=load_texture(sorted(glob.glob(os.path.join(sd, "textures", "*_D.png")))[0]))
    hj = body.rest[body.bones.index("head")][:3, 3]; c = hj + np.array([0, 0, 0.0])
    save_png(out, sheet([R.shot(v, center=c, half_h=0.24) for v in ("front", "front_left", "side", "back")], label=os.path.basename(sd)))
