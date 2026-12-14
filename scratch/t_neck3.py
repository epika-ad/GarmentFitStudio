import sys, pickle, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.core import collar as C, qa
if __name__ == "__main__":
    body = pickle.load(open("scratch/body.pkl", "rb"))
    fv, ff = worker.call("load_face", "C:/Users/user/Documents/CharacterFix/work/collars/face_O06.fbx", body)
    bix = {n: i for i, n in enumerate(body.bones)}
    sk = C.NeckSkin(fv, ff, body.rest[bix["neck_01"]][:3, 3], body.rest[bix["head"]][:3, 3])
    d = np.load("scratch/run_G03/debug_fit.npz"); G = d["GR"]; F = d["F"][d["keep"]]
    # undo the 0.6 neck weights is not possible exactly; recompute from fit weights saved before collar? use current as base and add more
    for amt, lo, hi in ((0.6, 0.03, 0.08), (0.85, 0.02, 0.06), (1.0, 0.02, 0.05)):
        t, r, a = sk.cyl(G)
        w = amt * np.clip((t - lo) / (hi - lo), 0, 1) * np.clip((sk.radius(t, a) + 0.06 - r) / 0.02, 0, 1)
        WI = d["TI"].copy(); WV = d["TW"].astype(float).copy(); nb = bix["neck_01"]
        m = w > 1e-3
        WV[m] *= (1 - w[m])[:, None]
        for i in np.where(m)[0]:
            s_ = np.where(WI[i] == nb)[0]; k = s_[0] if len(s_) else int(np.argmin(WV[i])); WI[i, k] = nb; WV[i, k] += w[i]
        res = []
        for pn, pose in list(qa.HEAD_POSES.items()):
            Dm = qa.fk(body, pose); used = np.unique(F); G2 = qa.skin(Dm, G[used], WI[used], WV[used]); M = Dm[nb]
            t_, r_, a_ = sk.cyl(G2); band = (t_ > 0) & (t_ < 0.10) & (r_ < 0.14); P = (G2[band] - M[:3, 3]) @ M[:3, :3]
            t2, r2, a2 = sk.cyl(P); key = (((a2 + np.pi) / (2 * np.pi) * 72).astype(int) % 72) * 40 + np.clip(((t2 + 0.02) / 0.005).astype(int), 0, 39)
            rmax = np.zeros(72 * 40); np.maximum.at(rmax, key, r2); outer = r2 > rmax[key] - 0.004
            sdv = sk.sdist(P[outer]); res.append("%s %d/%d" % (pn, int((sdv < -0.001).sum()), int((sdv < -0.003).sum())))
        print("follow %.2f from %d to %d cm: %s  (>1mm / >3mm)" % (amt, lo * 100, hi * 100, ", ".join(res)))
