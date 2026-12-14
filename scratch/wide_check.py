import sys, numpy as np; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.core import collar as collar_mod
C = sys.argv[1]; R = "output/newpeople"
a = np.load(R + "/%s_Tripo/debug_fit.npz" % C, allow_pickle=True); b = np.load(R + "/%s_TripoHug/debug_fit.npz" % C, allow_pickle=True)
body = load_body(str(b["body_path"])); bix = {n: i for i, n in enumerate(body.bones)}
fv, ff = load_face("input/newpeople/%s_face.fbx" % C, body)
skin = collar_mod.NeckSkin(fv, ff, body.rest[bix["neck_01"]][:3, 3], body.rest[bix["head"]][:3, 3])
G0, G1 = a["GR"], b["GR"]; d = np.linalg.norm(G1 - G0, axis=1); mv = d > 0.001
t0, r0, a0 = skin.cyl(G0); g0 = r0 - skin.radius(t0, a0); t1, r1, a1 = skin.cyl(G1); g1 = r1 - skin.radius(t1, a1)
ins = mv & (g0 < 0.004); out = mv & (g0 >= 0.004)
print("%s: moved %d points. %d were inside the neck: now %.1f..%.1f mm from the skin (median %.1f). %d were already outside: pushed out %.1f mm on average, at most %.1f mm; they now sit at most %.1f cm from the skin (before: at most %.1f cm)" % (
    C, mv.sum(), ins.sum(), 1000 * g1[ins].min(), 1000 * g1[ins].max(), 1000 * np.median(g1[ins]), out.sum(), 1000 * d[out].mean(), 1000 * d[out].max(), 100 * g1[out].max(), 100 * g0[out].max()))
