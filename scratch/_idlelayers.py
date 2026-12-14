import sys, os, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png
    from garmentfit.core import qa, uepose
    from garmentfit.core.weightrules import remap_to_body, _sparse
    C, run, fitnpy, out = sys.argv[1:5]
    facef = "input/newpeople/%s_face.fbx" % C
    body = worker.call("load_body", "input/newpeople/%s_body.fbx" % C); fv0, ff = worker.call("load_face", facef, body)
    fv = np.load(fitnpy) if os.path.isfile(fitnpy) else fv0
    FWI, FWV = _sparse(remap_to_body(worker.call("load_body", facef), body), 8)
    z = np.load(run + "/debug_fit.npz"); G = z["GR"]; F = z["F"][z["keep"]]; TI, TW = z["TI"], z["TW"]
    D = uepose.load(os.environ.get("POSE", "output/pilot/o10_pose.json"), body)[0]
    Fi = qa.skin(D, fv, FWI, FWV); Gi = qa.skin(D, G, TI, TW)
    import glob; bh = worker.call("load_body", glob.glob(run + "/*_body_hidden.fbx")[0])
    R = get_renderer(); R.clear_items(); R.add(Fi, ff, color=(0.95, 0.2, 0.2)); R.add(Gi, F, color=(0.75, 0.75, 0.7))
    try: R.add(qa.skin(D, bh.verts, bh.w_idx, bh.w_val), bh.faces, color=(0.2, 0.4, 0.95))
    except Exception as e: print("body skip", e)
    n1 = body.rest[body.bones.index("neck_01")][:3, 3]; c = (D[body.bones.index("neck_01")] @ np.r_[n1, 1])[:3] + np.array([0, 0, -0.05])
    save_png(out, sheet([R.shot(v, center=c, half_h=0.2) for v in ("front", "front_left", "side", "back")], label=C + " IDLE red=face blue=body"))
