import sys, glob, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png
    C, run, out = sys.argv[1:4]
    body = worker.call("load_body", run + "/%s_body_hidden.fbx" % C.replace("_prev1442", "") if False else glob.glob(run + "/*_body_hidden.fbx")[0])
    fb = worker.call("load_body", "input/newpeople/%s_body.fbx" % C.split("_Tripo")[0])
    fv, ff = worker.call("load_face", "input/newpeople/%s_face.fbx" % C.split("_Tripo")[0], fb)
    z = np.load(run + "/debug_fit.npz"); R = get_renderer(); R.clear_items()
    R.add(fv, ff, color=(0.95, 0.2, 0.2))                    # face mesh: RED
    R.add(body.verts, body.faces, color=(0.2, 0.4, 0.95))    # visible body (hidden parts removed): BLUE
    R.add(z["GR"], z["F"][z["keep"]], color=(0.75, 0.75, 0.7))   # jacket: grey
    c = fb.rest[fb.bones.index("neck_01")][:3, 3] + np.array([0, 0, -0.05])
    save_png(out, sheet([R.shot(v, center=c, half_h=0.2) for v in ("front", "front_left", "side", "back")], label=C + " red=face blue=body"))
