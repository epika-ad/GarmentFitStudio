# widen_show.py <C> <out.png>: how much the collar hug moved the garment (old fit <C>_Tripo vs <C>_TripoHug): numbers, a top-down slice at
# collar height (old white, widened red, neck skin beige) and a back / side view coloured by the move (blue 0 -> red 3 cm)
import sys, numpy as np, cv2; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.render.render import Renderer, sheet, VIEWS
C, out = sys.argv[1:3]; R = "output/newpeople"
a = np.load(R + "/%s_Tripo/debug_fit.npz" % C, allow_pickle=True); b = np.load(R + "/%s_TripoHug/debug_fit.npz" % C, allow_pickle=True)
G0, G1, F, keep = a["GR"], b["GR"], b["F"], b["keep"]; assert G0.shape == G1.shape
body = load_body(str(b["body_path"])); bix = {n: i for i, n in enumerate(body.bones)}; n1 = body.rest[bix["neck_01"]][:3, 3]
fv, ff = load_face("input/newpeople/%s_face.fbx" % C, body)
d = np.linalg.norm(G1 - G0, axis=1); mv = d > 0.001
print("%s: %d of %d garment points moved more than 1 mm; max %.1f cm, mean of moved %.1f cm; moved points lie %.1f..%.1f cm around neck_01 height;"
      " farthest moved point %.1f cm from the neck centre" % (C, mv.sum(), len(d), 100 * d.max(), 100 * d[mv].mean(), 100 * (G0[mv, 2].min() - n1[2]), 100 * (G0[mv, 2].max() - n1[2]),
      100 * np.linalg.norm((G0[mv] - n1)[:, :2], axis=1).max()))
# top-down slice
S = 900; sc = S / 0.24; img = np.full((S, S, 3), 40, np.uint8)
def pt(P): return np.c_[(P[:, 0] - n1[0]) * sc + S / 2, S / 2 - (P[:, 1] - n1[1]) * sc].astype(int)
zs = (n1[2] + 0.01, n1[2] + 0.03)
BV = body.verts
for P, col, r in ((BV[(BV[:, 2] > zs[0]) & (BV[:, 2] < zs[1]) & (np.linalg.norm((BV - n1)[:, :2], axis=1) < 0.09)], (150, 190, 230), 3), (G0[(G0[:, 2] > zs[0]) & (G0[:, 2] < zs[1])], (255, 255, 255), 3), (G1[(G1[:, 2] > zs[0]) & (G1[:, 2] < zs[1])], (40, 40, 255), 3)):
    for x, y in pt(P):
        if 0 <= x < S and 0 <= y < S: cv2.circle(img, (x, y), r, col, -1)
for i, t in enumerate(["seen from above, slice 1-3 cm above the neck base (collar height)", "beige = neck skin, white = collar before, red = collar widened", "grid 1 cm, front of the body at the bottom"]):
    cv2.putText(img, t, (12, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2)
for k in range(-15, 16):
    c = int(S / 2 + k * 0.01 * sc); cv2.line(img, (c, S - 18), (c, S - (30 if k % 5 == 0 else 24)), (200, 200, 200), 1)
# heat map render
Rn = Renderer((560, 560)); col = 0.03 + 0.94 * np.clip(d / 0.03, 0, 1)
tex = np.zeros((1, 256, 3), np.uint8); tex[0, :, 0] = np.linspace(40, 255, 256); tex[0, :, 2] = np.linspace(255, 40, 256); tex[0, :, 1] = 60
uvh = np.stack([col[F[keep]], np.full(F[keep].shape, 0.5)], -1).astype(np.float32)
Rn.add(G1, F[keep], uv=uvh, image=tex); Rn.add(fv, ff)
nz = lambda v: tuple(np.array(v) / np.linalg.norm(v)); VIEWS["bk2"] = nz((0, 1, 0.25)); VIEWS["sd2"] = nz((1, 0.3, 0.2))
hm = sheet([Rn.shot(v, center=n1 + np.array([0, 0, 0.0]), half_h=0.14) for v in ("bk2", "sd2")], label="move: blue 0, red 3 cm")
hm = cv2.cvtColor(hm, cv2.COLOR_RGB2BGR); hm = cv2.resize(hm, (int(hm.shape[1] * S / hm.shape[0]), S))
cv2.imwrite(out, np.hstack([img, hm]))
