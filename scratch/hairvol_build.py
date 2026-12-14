# hairvol_build.py <name> <body.fbx> <face.fbx> <src_head.fbx> <helmet.fbx> <in_colliders.npz> <out_dir>
# 16 Nov, user: "dont even dare to remove womens hair, shami should be over the hair". The shami was draped over the bare head.
# This puts the woman's real hair volume into the colliders: the groom's own "helmet" mesh (Hair_S_BobLayered_Helmet_LOD5, authored on
# SKM_Groom_Head_Legacy01) is moved onto her head the way the groom binding moves the strands: aligned on neck_01/head like the face,
# then every helmet point gets the offset between the groom head and her head at the nearest place. Inflated a little for loose strands.
import sys, os, json, numpy as np; sys.path.insert(0, ".")
from scipy.spatial import cKDTree
from garmentfit.io.fbx_read import load_body, load_face, load_garment, _load_fbx, _scene_conversion, _mesh_nodes, _mesh_arrays, _k, _xf, _mat
name, bodyf, facef, srcf, helmf, incol, out = sys.argv[1:8]; os.makedirs(out, exist_ok=True)
INFL = float(os.environ.get("HAIR_INFL", "0.004"))
body = load_body(bodyf); fv, ft = load_face(facef, body)

def face_xf(path):
    scene = _load_fbx(path); axes, um, C = _scene_conversion(scene)
    node, mesh = max(_mesh_nodes(scene), key=lambda nm: nm[1].num_vertices)
    V, tri, _, _, _ = _mesh_arrays(node, mesh, C)
    nodes = _k(scene.nodes); J = {}
    for i in range(len(nodes)):
        n = _k(nodes[i])
        if n.name in ("neck_01", "head"): J[n.name] = _xf(C, _mat(_k(n.node_to_world))[:3, 3][None])[0]
    bix = {n: i for i, n in enumerate(body.bones)}
    fn1, fh = J["neck_01"], J["head"]; bn1, bh = body.rest[bix["neck_01"]][:3, 3], body.rest[bix["head"]][:3, 3]
    a = (fh - fn1) / np.linalg.norm(fh - fn1); b = (bh - bn1) / np.linalg.norm(bh - bn1)
    v = np.cross(a, b); c = float(a @ b); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + K + K @ K / (1 + c)
    return V, tri, lambda P: (P - fn1) @ R.T + bn1

sv_raw, st, move = face_xf(srcf); sv = move(sv_raw)
H = load_garment(helmf); hv = move(H.verts); hf = H.faces
# offset groom head -> her head, per groom-head vertex (nearest point of her face), smoothed over neighbours, then onto the helmet
tf = cKDTree(fv); d, j = tf.query(sv); off = fv[j] - sv
ts = cKDTree(sv); dd, jj = ts.query(hv, k=12); w = 1.0 / (dd + 1e-4); w /= w.sum(1, keepdims=True)
hv2 = hv + (off[jj] * w[:, :, None]).sum(1)
# inflate along the normal (vertex normals of the helmet)
N = np.zeros_like(hv2); tri = hv2[hf]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
for k in range(3): np.add.at(N, hf[:, k], fn)
N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
cen = fv.mean(0)
if np.mean(np.sum((hv2 - cen) * N, 1)) < 0: N = -N
hv2 = hv2 + N * INFL
C = dict(np.load(incol)); C["HV"] = hv2; C["HT"] = hf
np.savez(out + "/colliders.npz", **C)
ftop, htop = float(fv[:, 2].max()), float(hv2[:, 2].max())
print("%s: helmet %d verts, top face %.3f hair %.3f (+%.1f cm), hair x %.3f..%.3f (face %.3f..%.3f), y %.3f..%.3f (face %.3f..%.3f), off mean %.1f cm max %.1f cm" % (
    name, len(hv2), ftop, htop, (htop - ftop) * 100, hv2[:, 0].min(), hv2[:, 0].max(), fv[:, 0].min(), fv[:, 0].max(),
    hv2[:, 1].min(), hv2[:, 1].max(), fv[:, 1].min(), fv[:, 1].max(), np.linalg.norm(off, axis=1).mean() * 100, np.linalg.norm(off, axis=1).max() * 100))
