import sys, glob, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png
    C, out = sys.argv[1:3]
    body = worker.call("load_body", "input/newpeople/%s_body.fbx" % C); fv, ff = worker.call("load_face", "input/newpeople/%s_face.fbx" % C, body)
    z = np.load(sys.argv[3] if len(sys.argv) > 3 else "output/newpeople/%s_Hat/wrap.npz" % C); R = get_renderer(); R.clear_items()
    R.add(fv, ff, color=(0.85, 0.66, 0.55)); R.add(z["G"], z["F"], color=(0.95, 0.95, 0.92))
    c = np.array([fv[:, 0].mean(), fv[:, 1].mean(), fv[:, 2].max() - 0.08])
    save_png(out, sheet([R.shot(v, center=c + np.array([0, 0, 0.03]), half_h=0.17) for v in ("front", "front_left", "side", "back")], label=C + " hat"))
