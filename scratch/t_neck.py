import sys, pickle, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.core import collar as C, qa
if __name__ == "__main__":
    body = pickle.load(open("scratch/body.pkl", "rb"))
    fv, ff = worker.call("load_face", "C:/Users/user/Documents/CharacterFix/work/collars/face_O06.fbx", body)
    bix = {n: i for i, n in enumerate(body.bones)}
    sk = C.NeckSkin(fv, ff, body.rest[bix["neck_01"]][:3, 3], body.rest[bix["head"]][:3, 3])
    d = np.load("scratch/run_G03/debug_fit.npz")
    G = d["GR"]; used = np.unique(d["F"][d["keep"]])
    t, r, a = sk.cyl(G[used]); band = (t > 0) & (t < 0.10) & (r < 0.14)
    sd = sk.sdist(G[used][band]); ins = np.isfinite(sd) & (sd < -0.001)
    ang = np.degrees(((a[band] - sk.chin + np.pi) % (2 * np.pi)) - np.pi)
    print("rest inside", ins.sum(), "of", band.sum(), "| by angle from chin:", np.histogram(np.abs(ang[ins]), bins=[0, 20, 45, 90, 135, 180])[0], "| heights cm", np.percentile(100 * t[band][ins], [0, 50, 100]).round(1) if ins.any() else "-", "depth cm", np.percentile(-100 * sd[ins], [50, 100]).round(2) if ins.any() else "-")
    print("chin angle deg", np.degrees(sk.chin), "face verts", len(fv))
