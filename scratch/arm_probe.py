# arm_probe.py <fit dir>: arm-weighted cloth points by distance to the arm bone line (upperarm -> hand), below / above the waist
import sys, numpy as np; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body
from garmentfit.core.weightrules import is_arm
R = sys.argv[1]; d = np.load(R + "/debug_fit.npz", allow_pickle=True); G, F, keep, TI, TW = d["GR"], d["F"], d["keep"], d["TI"], d["TW"]
body = load_body(str(d["body_path"])); bix = {n: i for i, n in enumerate(body.bones)}
arm_b = np.array([is_arm(n) for n in body.bones]); aw = np.where(TI >= 0, TW, 0) * arm_b[np.maximum(TI, 0)]; aw = aw.sum(1)
used = np.zeros(len(G), bool); used[F[keep].ravel()] = True
def seg(X, a, b):
    ab = b - a; u = np.clip(((X - a) @ ab) / (ab @ ab), 0, 1); return np.linalg.norm(X - (a + np.outer(u, ab)), axis=1)
dl = np.full(len(G), np.inf)
for s in "lr":
    U, L, H = [body.rest[bix[n + "_" + s]][:3, 3] for n in ("upperarm", "lowerarm", "hand")]
    dl = np.minimum(dl, np.minimum(seg(G, U, L), seg(G, L, H)))
zl = body.rest[bix["spine_02"]][2, 3]
for lab, m in (("below waist", G[:, 2] < zl), ("above waist", G[:, 2] >= zl)):
    mm = used & m & (aw > 0.05)
    print(lab, "arm-weighted points:", mm.sum())
    h, e = np.histogram(dl[mm], bins=[0, .04, .06, .08, .10, .12, .15, .20, .3, 1])
    print("  dist to arm bone (cm):", " ".join("%d-%d:%d" % (100 * e[i], 100 * e[i + 1], h[i]) for i in range(len(h))))
np.save(R + "/arm_dl.npy", dl)
