# shami_prep.py <name> <body.fbx> <face.fbx> <outdir> (16 Nov night; user: "marigos shami ... perfectly over her head and that shami should be
# the same for other women too, if you want decorate it with albanian stuff but really minimal"):
#   colliders.npz for proc_any.py (head = the face mesh itself, no hair hull, so the shami hugs the head) + the height parameters relative
#   to the head top (Marigo's 11 Nov values), and the shared linen texture with one thin, minimal red/black band near the hem.
import sys, os, json, numpy as np, cv2; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body as _lb, load_face as _lf
name, bodyf, facef, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
body = _lb(bodyf); fv, ff = _lf(facef, body)
bix = {n: i for i, n in enumerate(body.bones)}; zc = body.rest[bix["spine_04"]][2, 3]
bm = (body.verts[body.faces][:, :, 2].min(1) > zc)
BT = body.faces[bm]; used = np.unique(BT); remap = -np.ones(len(body.verts), int); remap[used] = np.arange(len(used))
top = float(fv[:, 2].max())
np.savez(out + "/colliders.npz", FV=fv, FT=ff, BV=body.verts[used], BT=remap[BT], HV=fv, HT=ff, top=np.array(top))
P = dict(OFF=0.012, ZEAR=top - 0.1088, HEM_BACK=top - 0.3288, HEM_SIDE=top - 0.2988)
json.dump(P, open(out + "/params.json", "w")); print(name, "top %.3f" % top, P)
T = os.path.join(os.path.dirname(out), "shami_D.png")
if not os.path.exists(T):
    S = 2048; rng = np.random.default_rng(7)
    base = np.full((S, S, 3), (226, 230, 234), np.float32)                       # warm off-white linen (BGR)
    weave = (np.sin(np.arange(S) * 2 * np.pi / 3.0)[None, :] + np.sin(np.arange(S) * 2 * np.pi / 3.0)[:, None]) * 2.5
    base += weave[:, :, None] + rng.normal(0, 2.2, (S, S, 1)); base = cv2.GaussianBlur(base, (3, 3), 0)
    # one thin band near the hem (v 0.93-0.95 -> image rows (1-v)*S): two red lines with small red/black diamonds between
    r0, r1 = int((1 - 0.952) * S), int((1 - 0.928) * S); RED = (40, 40, 160); BLK = (40, 35, 35)
    base[r0:r0 + 5] = RED; base[r1 - 5:r1] = RED
    mid = (r0 + r1) // 2; h = (r1 - r0) // 2 - 9
    for x in range(0, S, 32):
        pts = np.array([[x + 16, mid - h], [x + 16 + h, mid], [x + 16, mid + h], [x + 16 - h, mid]], np.int32)
        cv2.fillPoly(base, [pts], RED if (x // 32) % 2 == 0 else BLK)
    cv2.imwrite(T, np.clip(base, 0, 255).astype(np.uint8)); print("texture", T)
