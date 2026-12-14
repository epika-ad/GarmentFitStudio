# leg_side_weights.py <garment.fbx> <body.fbx> <out.fbx> (16 Nov, GN04): on each trouser leg, skin weights that belong to the OTHER leg's
# bones (thigh/calf/foot/ball/toes *_r on the left leg and *_l on the right) are moved to the same bone of the leg they sit on; shape untouched.
import sys, re, numpy as np; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body
from garmentfit.io.fbx_write import write_skinned_garment
gf, bf, of = sys.argv[1:4]
g = load_body(gf); b = load_body(bf); bi = {n: i for i, n in enumerate(b.bones)}
TI = np.array([[bi[g.bones[j]] for j in row] for row in g.w_idx]); TW = g.w_val.astype(np.float64).copy()
LEG = re.compile(r"^(thigh|calf|foot|ball|ankle|knee|.*toe).*_(l|r)$")
P = lambda n: b.rest[bi[n]][:3, 3]; xl, xr = P("thigh_l")[0], P("thigh_r")[0]; zc = P("pelvis")[2]
V = g.verts; dom = np.array([b.bones[TI[i][np.argmax(TW[i])]] for i in range(len(V))])
legv = np.array([bool(LEG.match(d)) for d in dom]) & (V[:, 2] < zc)
side = np.where(np.abs(V[:, 0] - xl) < np.abs(V[:, 0] - xr), "l", "r")
moved = 0.0; nv = 0
for i in np.where(legv)[0]:
    s = side[i]; o = "r" if s == "l" else "l"; ch = False
    for k in range(TI.shape[1]):
        n = b.bones[TI[i, k]]
        if TW[i, k] > 0 and LEG.match(n) and n.endswith("_" + o):
            tgt = n[:-1] + s
            if tgt in bi: TI[i, k] = bi[tgt]; moved += TW[i, k]; ch = True
    # merge duplicate bone slots after the swap
    if ch:
        nv += 1; d = {}
        for k in range(TI.shape[1]): d[TI[i, k]] = d.get(TI[i, k], 0) + TW[i, k]
        it = sorted(d.items(), key=lambda t: -t[1])[:TI.shape[1]]; TI[i] = 0; TW[i] = 0
        for k, (j, w) in enumerate(it): TI[i, k] = j; TW[i, k] = w
        TW[i] /= max(TW[i].sum(), 1e-9)
write_skinned_garment(of, b, V, g.faces, g.uv, g.mat, g.material_names, TI, TW.astype(np.float32), mesh_name=g.mesh_name or "SK_Garment")
print("leg verts %d, verts changed %d, weight moved %.1f (thigh_l x %.3f, thigh_r x %.3f)" % (legv.sum(), nv, moved, xl, xr))
