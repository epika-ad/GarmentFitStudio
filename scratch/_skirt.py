import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    C = sys.argv[1]; run = sys.argv[2]
    body = worker.call("load_body", "input/newpeople/%s_body.fbx" % C); fv, ff = worker.call("load_face", "input/newpeople/%s_face.fbx" % C, body)
    z = np.load(run + "/debug_fit.npz"); G = z["GR"]; F = z["F"][z["keep"]]
    bix = {n: i for i, n in enumerate(body.bones)}; n1 = body.rest[bix["neck_01"]][:3, 3]
    r = np.linalg.norm((fv - n1)[:, :2], axis=1); az = np.degrees(np.arctan2(fv[:, 0] - n1[0], -(fv[:, 1] - n1[1])))
    rg = np.linalg.norm((G - n1)[:, :2], axis=1); ag = np.degrees(np.arctan2(G[:, 0] - n1[0], -(G[:, 1] - n1[1])))
    print("neck_01", n1.round(3), "face z min %.3f" % fv[:, 2].min())
    for lo in range(-180, 180, 30):
        ms = (az >= lo) & (az < lo + 30) & (r > 0.075); mg = (ag >= lo) & (ag < lo + 30) & (rg > 0.06) & (rg < 0.25) & (G[:, 2] > n1[2] - 0.15)
        if ms.sum() == 0 or mg.sum() == 0: continue
        # per skin point: highest cloth z at similar radius (+-2 cm) in this sector
        above = 0; worst = 0
        for p in np.where(ms)[0]:
            near = mg & (np.abs(rg - r[p]) < 0.02)
            if near.sum() < 3: continue
            ct = G[near, 2].max(); d = fv[p, 2] - ct
            if d > 0.003: above += 1; worst = max(worst, d)
        print("az %4d..%4d: skirt pts %4d (r %.0f-%.0f cm, z %.3f-%.3f) | above cloth top %d, max %.1f cm" % (lo, lo + 30, ms.sum(), 100 * r[ms].min(), 100 * r[ms].max(), fv[ms, 2].min(), fv[ms, 2].max(), above, 100 * worst))
