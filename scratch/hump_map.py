import sys, os, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.core.fitgates import humps
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png
    d = sys.argv[1]; z = np.load(os.path.join(d, "debug_fit.npz"))
    GR, A, F, keep = z["GR"], z["aligned"], z["F"], z["keep"]; Fk = F[keep]
    used = np.zeros(len(GR), bool); used[Fk.ravel()] = True
    h = humps(GR, A, Fk, used)
    m = h > 0.004; print("over 4mm", m.sum(), "z", np.percentile(GR[m, 2], [5, 50, 95]).round(2), "|x|", np.percentile(np.abs(GR[m, 0]), [5, 50, 95]).round(2))
    disp = np.linalg.norm(GR - A, axis=1); print("displacement fit vs aligned: median %.1f cm, p95 %.1f cm, max %.1f cm" % (100*np.median(disp[used]), 100*np.percentile(disp[used], 95), 100*disp[used].max()))
    R = get_renderer(); R.clear_items()
    t = np.clip(h / 0.01, 0, 1); col = np.c_[0.55 + 0.45 * t, 0.55 - 0.4 * t, 0.55 - 0.4 * t]
    fc = col[Fk].mean(1)
    for k in range(0, 10):
        sel = (fc[:, 1] >= 0.55 - 0.4 * (k + 1) / 10 - 1e-6) & (fc[:, 1] < 0.55 - 0.4 * k / 10 + 1e-6)
        if sel.any(): R.add(GR, Fk[sel], color=tuple(fc[sel].mean(0)))
    save_png(os.path.join(d, "humps.png"), sheet([R.shot(v) for v in ("front", "side", "back")], label="humps (red = 1 cm)"))
    R.clear_items(); R.add(A, Fk, color=(0.6, 0.6, 0.6)); save_png(os.path.join(d, "aligned.png"), sheet([R.shot(v) for v in ("front", "side")], label="source aligned"))
