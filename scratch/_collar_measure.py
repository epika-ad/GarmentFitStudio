import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    for C, run in (("Luigj", "output/heroes/Luigj_Keep"), ("Isa", "output/heroes/Isa_Keep"), ("Dom", "output/heroes/Dom_Keep")):
        body = worker.call("load_body", "input/heroes/%s_body.fbx" % C); fv, ff = worker.call("load_face", "input/heroes/%s_face.fbx" % C, body)
        z = np.load(run + "/debug_fit.npz"); G = z["GR"]; F = z["F"][z["keep"]]; Gv = G[np.unique(F)]
        n1 = body.rest[body.bones.index("neck_01")][:3, 3]; n2 = body.rest[body.bones.index("neck_02")][:3, 3]; hd = body.rest[body.bones.index("head")][:3, 3]
        ax = n1[:2]
        # collar top: highest cloth point near the neck axis (within 9 cm)
        rG = np.linalg.norm(Gv[:, :2] - ax, axis=1); near = Gv[rG < 0.09]; ztop = near[:, 2].max()
        out = []
        for dz in (0.005, 0.015, 0.025):
            zc = ztop - dz
            band = Gv[(np.abs(Gv[:, 2] - zc) < 0.004) & (rG < 0.12)]; rc = np.linalg.norm(band[:, :2] - ax, axis=1)
            fb = fv[(np.abs(fv[:, 2] - zc) < 0.004)]; rf = np.linalg.norm(fb[:, :2] - ax, axis=1); rf = rf[rf < 0.09]
            out.append("z=top-%.1fcm: collar inner r %.1f cm (median of cloth %.1f) | neck r median %.1f max %.1f cm" % (100 * dz, 100 * np.percentile(rc, 5), 100 * np.median(rc), 100 * np.median(rf), 100 * np.percentile(rf, 95)))
        print("%s: collar top %.1f cm (neck_01 %.1f, neck_02 %.1f, head %.1f)" % (C, 100 * ztop, 100 * n1[2], 100 * n2[2], 100 * hd[2]))
        for o in out: print("   ", o)
