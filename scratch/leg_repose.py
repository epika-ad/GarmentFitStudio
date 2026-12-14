# leg_repose.py <garment.fbx> <body.fbx> <out.fbx> (16 Nov, GN04): the fit left both trouser legs ~14 cm sideways of the body's legs
# (left trouser between the feet -> weights from both legs -> thin twisted leg in Play). Each trouser leg is turned rigidly about its hip
# in the frontal plane so the shoe sits on the body's foot (turn faded out towards the crotch), then its leg weights are moved to its own
# side. Shape kept (posing only).
import sys, re, numpy as np; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body
from garmentfit.io.fbx_write import write_skinned_garment
gf, bf, of = sys.argv[1:4]
g = load_body(gf); b = load_body(bf); bi = {n: i for i, n in enumerate(b.bones)}
TI = np.array([[bi[g.bones[j]] for j in row] for row in g.w_idx]); TW = g.w_val.astype(np.float64).copy()
P = lambda n: b.rest[bi[n]][:3, 3]; V = g.verts.copy()
LEG = re.compile(r"^(thigh|calf|foot|ball|ankle|knee|.*toe).*_(l|r)$")
dom = np.array([b.bones[TI[i][np.argmax(TW[i])]] for i in range(len(V))]); legd = np.array([bool(LEG.match(d)) for d in dom])
low = (V[:, 2] > 0.06) & (V[:, 2] < 0.14) & legd; xs = np.sort(V[low, 0]); cut = xs[np.argmax(np.diff(xs))] + np.diff(xs).max() / 2
Z0, Z1 = 0.80, 0.62                                  # no turn above Z0 (crotch / cape), full turn below Z1
out = []
for s, sel in (("l", V[:, 0] > cut), ("r", V[:, 0] <= cut)):
    m = sel & legd & (V[:, 2] < Z0)
    H = P("thigh_" + s); ft = V[m & (V[:, 2] < 0.14)].mean(0); tgt = P("foot_" + s)
    ax = (H - ft) / np.linalg.norm(H - ft); q = V - ft; dist = np.linalg.norm(q - np.outer(q @ ax, ax), axis=1)
    m = m & (dist < 0.14)                             # trouser tube only (the one-sided cape hangs farther out)
    a0 = np.arctan2(ft[0] - H[0], H[2] - ft[2]); a1 = np.arctan2(tgt[0] - H[0], H[2] - tgt[2]); th = a1 - a0
    t = np.clip((Z0 - V[m, 2]) / (Z0 - Z1), 0, 1); f = t * t * (3 - 2 * t); ang = -th * f   # sign: positive th moves the foot towards +x
    d = V[m] - H; c, sn = np.cos(ang), np.sin(ang)
    V[m, 0] = H[0] + c * d[:, 0] + sn * d[:, 2]; V[m, 2] = H[2] - sn * d[:, 0] + c * d[:, 2]
    out.append("%s leg: %d verts, foot x %.3f -> body foot x %.3f, turn %.1f deg" % (s, m.sum(), ft[0], tgt[0], np.degrees(th)))
    o = "r" if s == "l" else "l"
    for i in np.where(sel & legd)[0]:
        ch = False
        for k in range(TI.shape[1]):
            n = b.bones[TI[i, k]]
            if TW[i, k] > 0 and LEG.match(n) and n.endswith("_" + o) and (n[:-1] + s) in bi: TI[i, k] = bi[n[:-1] + s]; ch = True
        if ch:
            dd = {}
            for k in range(TI.shape[1]): dd[TI[i, k]] = dd.get(TI[i, k], 0) + TW[i, k]
            it = sorted(dd.items(), key=lambda q: -q[1])[:TI.shape[1]]; TI[i] = 0; TW[i] = 0
            for k, (j, w) in enumerate(it): TI[i, k] = j; TW[i, k] = w
            TW[i] /= max(TW[i].sum(), 1e-9)
write_skinned_garment(of, b, V, g.faces, g.uv, g.mat, g.material_names, TI, TW.astype(np.float32), mesh_name=g.mesh_name or "SK_Garment")
print("cut x %.3f" % cut); print("\n".join(out))
