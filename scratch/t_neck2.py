import sys, pickle, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.core import collar as C, qa
if __name__ == "__main__":
    body = pickle.load(open("scratch/body.pkl", "rb"))
    fv, ff = worker.call("load_face", "C:/Users/user/Documents/CharacterFix/work/collars/face_O06.fbx", body)
    bix = {n: i for i, n in enumerate(body.bones)}
    sk = C.NeckSkin(fv, ff, body.rest[bix["neck_01"]][:3, 3], body.rest[bix["head"]][:3, 3])
    d = np.load("scratch/run_G03/debug_fit.npz"); G = d["GR"]; F = d["F"][d["keep"]]; WI, WV = d["TI"], d["TW"]
    used = np.unique(F); G = G; 
    for pn, pose in [("rest", {})] + list(qa.HEAD_POSES.items()):
        Dm = qa.fk(body, pose); G2 = qa.skin(Dm, G[used], WI[used], WV[used]) if pose else G[used]
        M = Dm[bix["neck_01"]]; t, r, a = sk.cyl(G2); band = (t > 0) & (t < 0.10) & (r < 0.14)
        P = (G2[band] - M[:3, 3]) @ M[:3, :3]; t2, r2, a2 = sk.cyl(P)
        key = (((a2 + np.pi) / (2 * np.pi) * 72).astype(int) % 72) * 40 + np.clip(((t2 + 0.02) / 0.005).astype(int), 0, 39)
        rmax = np.zeros(72 * 40); np.maximum.at(rmax, key, r2); outer = r2 > rmax[key] - 0.004
        sdv = sk.sdist(P[outer]); ins = np.isfinite(sdv) & (sdv < -0.001)
        ang = np.degrees(((a2[outer] - sk.chin + np.pi) % (2 * np.pi)) - np.pi)
        print("%-5s visible-inside %4d | |angle from chin| hist [0,20,45,90,135,180]: %s | height cm %s | depth cm %s" % (pn, ins.sum(), np.histogram(np.abs(ang[ins]), bins=[0, 20, 45, 90, 135, 180])[0], np.percentile(100 * t2[outer][ins], [0, 50, 100]).round(1) if ins.any() else "-", np.percentile(-100 * sdv[ins], [50, 95, 100]).round(2) if ins.any() else "-"))
