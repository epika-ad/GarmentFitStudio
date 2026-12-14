"""Hooded shawl / cape onto a MetaHuman: uniform scale from crown-to-hem length, hood on the head, cape on the shoulders,
pushed clear of head, neck and outfit; weights: head for the hood, the outfit's own weights for the cape, blended over the neck.
usage: hood_fit.py <hood.fbx> <body.fbx> <face.fbx> <outfit.fbx> <out.fbx> [cape_below_shoulder_cm=20] [margin_mm=7]"""
import sys, os, numpy as np
sys.path.insert(0, ".")
import trimesh
from scipy.spatial import cKDTree
from garmentfit.io import worker
from garmentfit.io.fbx_write import write_skinned_garment
from garmentfit.io.fbx_read import find_textures
if __name__ == "__main__":
    hood_p, body_p, face_p, out_p, dst = sys.argv[1:6]
    below = float(sys.argv[6]) / 100 if len(sys.argv) > 6 else 0.20; margin = float(sys.argv[7]) / 1000 if len(sys.argv) > 7 else 0.007
    body = worker.call("load_body", body_p); face = worker.call("load_face", face_p, body); outfit = worker.call("load_body", out_p); g = worker.call("load_garment", hood_p)
    bi = {n: i for i, n in enumerate(body.bones)}; J = lambda n: body.rest[bi[n]][:3, 3]
    F = np.asarray(face[0] if isinstance(face, tuple) else face); O = outfit.verts; G = g.verts.copy()
    # which way does the body face? (nose side of the face mesh)
    hc = J("head"); top = F[:, 2].max()
    eyez = top - 0.12; band = F[np.abs(F[:, 2] - eyez) < 0.01]; fwd_y = np.sign(np.median(band[:, 1]) - hc[1]) or -1.0
    # hood front: the face opening is where the upper part of the hood is open; its vertices are the least dense side at head height
    gtop = G[:, 2].max(); gh = G[:, 2].min(); up = G[G[:, 2] > gtop - 0.35 * (gtop - gh)]
    gy = np.sign(np.mean(up[:, 1]) - np.median(G[:, 1]))   # hood mass leans backwards: opening is on the other side
    flip = (gy == fwd_y) != bool(int(os.environ.get("HOOD_FLIP", "0")))
    if flip: G[:, 1] *= -1; G[:, 0] *= -1        # turn the hood 180 degrees to face the same way as the body
    sh = max(J("clavicle_l")[2], J("upperarm_l")[2]); length = (top + 0.015) - (sh - below)
    s = length / (gtop - gh); G = G * s
    gtop = G[:, 2].max(); up = G[G[:, 2] > gtop - 0.30 * (G[:, 2].max() - G[:, 2].min())]
    head = F[F[:, 2] > top - 0.18]
    t = np.array([head[:, 0].mean() - up[:, 0].mean(), (head[:, 1].mean() - fwd_y * 0.01) - up[:, 1].mean(), (top + 0.015) - gtop])
    G = G + t
    print("body faces %sY; scale %.3f (crown-to-hem %.1f cm); offset %s cm" % ("+" if fwd_y > 0 else "-", s, 100 * length, np.round(100 * t, 1)))
    # push clear of head/neck skin and of the outfit
    obst = trimesh.Trimesh(np.vstack([F, O]), np.vstack([np.asarray(worker.call("load_face_faces", face_p)) if False else np.zeros((0, 3), int), np.zeros((0, 3), int)]), process=False) if False else None
    tmO = trimesh.Trimesh(O, outfit.faces, process=False); Osamp = trimesh.sample.sample_surface(tmO, 120000, seed=1)[0]; Osamp = Osamp[Osamp[:, 2] > sh - 0.3]
    S_pts = np.vstack([F, O, Osamp, body.verts[body.verts[:, 2] > sh - 0.25]] + ([np.load(os.environ['HAIR_NPY'])] if os.environ.get('HAIR_NPY') else []))
    print('obstacle points', len(S_pts))
    tree = cKDTree(S_pts)
    # outward direction: away from the nearest body axis point (head centre for the hood, neck/shoulder line for the cape)
    nb = cKDTree(G).query(G, k=10)[1]
    for it in range(25):
        d, j = tree.query(G)
        axis = np.where((G[:, 2] > J("neck_02")[2] if "neck_02" in bi else G[:, 2] > hc[2] - 0.05)[:, None], hc[None, :], np.c_[np.full(len(G), J("spine_05")[0]), np.full(len(G), J("spine_05")[1]), G[:, 2]])
        out = G - axis; out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        inside = (np.einsum("ij,ij->i", G - S_pts[j], out) < 0) | (d < margin)
        push = np.where(inside, np.maximum(margin - np.where(np.einsum("ij,ij->i", G - S_pts[j], out) < 0, -d, d), 0) + 0.001, 0.0)
        if (push > 0).sum() == 0: break
        disp = out * push[:, None]; disp = disp[nb].mean(1) * 0.6 + disp * 0.4
        G = G + disp
    d, j = tree.query(G); print("after push: %d of %d points closer than %.0f mm" % ((d < margin * 0.8).sum(), len(G), margin * 1000))
    # weights
    z_neck_top = F[:, 2].min() + 0.06; z_cape = sh - 0.01
    wh = np.clip((G[:, 2] - z_cape) / (z_neck_top - z_cape), 0, 1); wh = wh * wh * (3 - 2 * wh)
    oname = {i: n for i, n in enumerate(outfit.bones)}; _, oj = cKDTree(O).query(G)
    K = 6; WI = np.zeros((len(G), K), np.int32); WV = np.zeros((len(G), K), np.float32)
    for v in range(len(G)):
        acc = {}
        for k in range(outfit.w_idx.shape[1]):
            bi_o = outfit.w_idx[oj[v], k]; w = outfit.w_val[oj[v], k]
            if bi_o >= 0 and w > 0 and oname[bi_o] in bi: acc[bi[oname[bi_o]]] = acc.get(bi[oname[bi_o]], 0) + w * (1 - wh[v])
        acc[bi["head"]] = acc.get(bi["head"], 0) + wh[v]
        top6 = sorted(acc.items(), key=lambda x: -x[1])[:K]; ssum = sum(w for _, w in top6) or 1
        for k, (b_, w) in enumerate(top6): WI[v, k] = b_; WV[v, k] = w / ssum
    tex = find_textures(hood_p)
    write_skinned_garment(dst, body, G, g.faces, g.uv, g.mat, g.material_names, WI, WV, textures=tex, mesh_name="SK_HoodedShawl")
    print("written", dst, "textures", tex)
