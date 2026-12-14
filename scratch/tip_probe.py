# tip_probe.py <Oxx> [out.png] (15 Nov): measure the cape officials' shirt-collar tips (cloth near the neck, by height and angle) on the
# saved collar-hug fit, and render a neck close-up (front, front_left, front_right) of the fit as it is now.
import sys, os, numpy as np; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.library import Library
from garmentfit.core import collar as collar_mod
OFF = sys.argv[1]; R = "output/capehug/%s_NorthCapeHug" % OFF
body = load_body(Library().files("Officials (O06)")["body"])
fv, ff = load_face("output/faces/%s_face.fbx" % OFF, body)
bix = {n: i for i, n in enumerate(body.bones)}
skin = collar_mod.NeckSkin(fv, ff, body.rest[bix["neck_01"]][:3, 3], body.rest[bix["head"]][:3, 3])
d = np.load(R + "/debug_fit.npz", allow_pickle=True); GR, F, keep, uv = d["GR"], d["F"], d["keep"], d["uv"]
used = np.zeros(len(GR), bool); used[F[keep].ravel()] = True
t, r, a = skin.cyl(GR); SK = skin.radius(t, a); gap = r - SK
print("chin angle %.0f deg" % np.degrees(skin.chin))
near = used & (gap < 0.03) & (t > 0.0) & (t < 0.14)
rel = np.degrees((a - skin.chin + np.pi) % (2 * np.pi) - np.pi)       # 0 = front (chin), +-90 = sides, 180 = back
for lo in range(-180, 180, 15):
    m = near & (rel >= lo) & (rel < lo + 15)
    if m.any():
        print("angle %4d..%4d: %4d pts  top t %.3f  gap at top %+.3f  gap min %+.3f" % (lo, lo + 15, m.sum(), t[m].max(), gap[m][np.argmax(t[m])], gap[m].min()))
# face jaw height per angle: lowest face point with r > neck skin + 1.5 cm in front half (the jaw underside)
ft, fr, fa = skin.ft, skin.fr, skin.fa; frel = np.degrees((fa - skin.chin + np.pi) % (2 * np.pi) - np.pi)
fsk = skin.radius(ft, fa)
for lo in range(-120, 121, 15):
    m = (frel >= lo) & (frel < lo + 15) & (ft > 0.04) & (ft < 0.16) & (fr < 0.12)
    if m.any():
        print("face %4d..%4d: skin t range %.3f..%.3f" % (lo, lo + 15, ft[m].min(), ft[m].max()))
if len(sys.argv) > 2:
    import cv2
    from garmentfit.render.render import Renderer, sheet
    im = cv2.imread(R + "/textures/%s_NorthCapeHug_D.png" % OFF); tex = cv2.cvtColor(cv2.resize(im, (2048, 2048)), cv2.COLOR_BGR2RGB)
    G2 = np.load(sys.argv[3]) if len(sys.argv) > 3 else GR
    Rn = Renderer((560, 840)); Rn.add(G2, F[keep], uv=uv[keep], image=tex); Rn.add(skin.mesh.vertices, skin.mesh.faces)
    c = body.rest[bix["neck_01"]][:3, 3] + skin.ax * 0.06
    img = sheet([Rn.shot(v, center=c, half_h=0.12) for v in ("front", "front_left", "front_right")], label=OFF)
    cv2.imwrite(sys.argv[2], cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
