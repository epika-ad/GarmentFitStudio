# ring_gap.py <C> <out.png>: collar inner edge vs neck skin, all round the neck at collar height (1-3 cm above neck_01), before and after
# the collar widening: per 15-degree direction the distance of the nearest collar cloth to the skin (negative = inside the neck)
import sys, numpy as np, cv2; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.library import Library
from garmentfit.core import collar as collar_mod
C, out = sys.argv[1:3]; R = "output/newpeople"
a = np.load(R + "/%s_Tripo/debug_fit.npz" % C, allow_pickle=True); b = np.load(R + "/%s_TripoHug/debug_fit.npz" % C, allow_pickle=True)
body = load_body(str(b["body_path"])); bix = {n: i for i, n in enumerate(body.bones)}
fv, ff = load_face("input/newpeople/%s_face.fbx" % C, body)
skin = collar_mod.NeckSkin(fv, ff, body.rest[bix["neck_01"]][:3, 3], body.rest[bix["head"]][:3, 3])
res = {}
for lab, d in (("before", a), ("after", b)):
    G, F, keep = d["GR"], d["F"], d["keep"]; used = np.zeros(len(G), bool); used[F[keep].ravel()] = True
    t, r, ang = skin.cyl(G); gap = r - skin.radius(t, ang); rel = np.degrees((ang - skin.chin + np.pi) % (2 * np.pi) - np.pi)
    m = used & (t > 0.01) & (t < 0.03) & (gap > -0.04) & (gap < 0.05)
    res[lab] = [(gap[m & (np.abs(((rel - x + 180) % 360) - 180) < 7.5)].min() if (m & (np.abs(((rel - x + 180) % 360) - 180) < 7.5)).any() else np.nan) for x in range(-180, 180, 15)]
S = 900; img = np.full((S, S, 3), 35, np.uint8); c = (S // 2, S // 2 + 20); k = 2600   # px per metre
r0 = 0.06   # draw the skin as a circle of 6 cm, the collar at 6 cm + its distance from the skin (shape of the neck simplified to a circle)
cv2.circle(img, c, int(r0 * k), (150, 190, 230), -1)
for lab, col in (("before", (200, 200, 200)), ("after", (60, 60, 255))):
    pts = []
    for i, x in enumerate(range(-180, 180, 15)):
        g = res[lab][i]
        if np.isnan(g): pts.append(None); continue
        th = np.radians(x + 90); rr = (r0 + g) * k; pts.append((int(c[0] + rr * np.cos(th)), int(c[1] + rr * np.sin(th))))
    for i in range(len(pts)):
        p, q = pts[i], pts[(i + 1) % len(pts)]
        if p and q: cv2.line(img, p, q, col, 4)
        if p: cv2.circle(img, p, 6, col, -1)
for i, x in enumerate(range(-180, 180, 45)):
    j = (x + 180) // 15; th = np.radians(x + 90); rr = (r0 + 0.07) * k; p = (int(c[0] + rr * np.cos(th)) - 70, int(c[1] + rr * np.sin(th)))
    g0, g1 = res["before"][j], res["after"][j]
    cv2.putText(img, "%s -> %s" % ("%+.1f" % (100 * g0) if not np.isnan(g0) else "-", "%+.1f cm" % (100 * g1) if not np.isnan(g1) else "-"), p, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
for i, s in enumerate(["%s collar seen from above (front of the body at the bottom)" % C, "beige = neck   grey = collar before   red = collar now",
                       "numbers = collar to skin: minus = INSIDE the neck"]):
    cv2.putText(img, s, (12, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 235, 235), 2)
cv2.putText(img, "back", (c[0] - 30, c[1] - int((r0 + 0.10) * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
cv2.putText(img, "front", (c[0] - 35, c[1] + int((r0 + 0.11) * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
cv2.imwrite(out, img)
print(C, "before", " ".join("%+.1f" % (100 * g) for g in res["before"])); print(C, "after ", " ".join("%+.1f" % (100 * g) for g in res["after"]))
