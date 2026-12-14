"""Skin a modelled headscarf (fit-space npz with V, F, UV from Blender) to a MetaHuman body and write the FBX.
Cap: 100 % head. Hanging part: blends from head (at the jaw) to the body's own skin weights at the shoulders, using only
spine/neck/clavicle bones so the arms never pull the veil. usage: scarf_skin.py <scarf.npz> <body.fbx> <out.fbx> [z_head z_body] (m)"""
import sys, os, numpy as np
sys.path.insert(0, ".")
from scipy.spatial import cKDTree
from garmentfit.io import worker
from garmentfit.io.fbx_write import write_skinned_garment
if __name__ == "__main__":
    src, body_p, dst = sys.argv[1:4]
    zh = float(sys.argv[4]) if len(sys.argv) > 4 else 1.55; zb = float(sys.argv[5]) if len(sys.argv) > 5 else 1.42
    S = np.load(src); G = S["V"].astype(float); Fc = S["F"].astype(np.int64); UV = S["UV"].astype(float)
    body = worker.call("load_body", body_p); bi = {n: i for i, n in enumerate(body.bones)}
    if os.environ.get("OUTFIT"):                       # push the hanging part clear of the clothes (vest, collar)
        import trimesh
        ot = worker.call("load_body", os.environ["OUTFIT"]); tm = trimesh.Trimesh(ot.verts, ot.faces, process=False)
        Sp = np.vstack([trimesh.sample.sample_surface(tm, 200000, seed=1)[0], ot.verts]); Sp = Sp[Sp[:, 2] > zb - 0.15]
        tree = cKDTree(Sp); hc = body.rest[bi["head"]][:3, 3]; nb = cKDTree(G).query(G, k=10)[1]; m = 0.009
        for it in range(30):
            d, j = tree.query(G); out = G - np.c_[np.full(len(G), hc[0]), np.full(len(G), hc[1]), G[:, 2]]
            out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9; sd = np.einsum("ij,ij->i", G - Sp[j], out)
            push = np.where((G[:, 2] < zh) & ((sd < 0) | (d < m)), m - np.where(sd < 0, -d, d) + 0.001, 0.0)
            if (push > 0).sum() == 0: break
            disp = out * push[:, None]; G = G + disp[nb].mean(1) * 0.6 + disp * 0.4
        d, j = tree.query(G); print("outfit push: %d iterations, %d points still closer than 7 mm" % (it, ((d < 0.007) & (G[:, 2] < zh)).sum()))
    allowed = {bi[n] for n in ("spine_03", "spine_04", "spine_05", "neck_01", "neck_02", "head", "clavicle_l", "clavicle_r") if n in bi}
    wh = np.clip((G[:, 2] - zb) / (zh - zb), 0, 1); wh = wh * wh * (3 - 2 * wh)
    _, nj = cKDTree(body.verts).query(G)
    K = 6; WI = np.zeros((len(G), K), np.int32); WV = np.zeros((len(G), K), np.float32)
    for v in range(len(G)):
        acc = {}; b = {}
        for k in range(body.w_idx.shape[1]):
            j = int(body.w_idx[nj[v], k]); w = float(body.w_val[nj[v], k])
            if j >= 0 and w > 0 and j in allowed: b[j] = b.get(j, 0) + w
        if not b: b = {bi["spine_05"]: 1.0}
        sb = sum(b.values())
        for j, w in b.items(): acc[j] = acc.get(j, 0) + (1 - wh[v]) * w / sb
        acc[bi["head"]] = acc.get(bi["head"], 0) + wh[v]
        top = sorted(acc.items(), key=lambda x: -x[1])[:K]; s = sum(w for _, w in top) or 1
        for k, (j, w) in enumerate(top): WI[v, k] = j; WV[v, k] = w / s
    col = None
    if os.environ.get("CLOTH_MAXCM"):                     # red = cloth max distance / 20 cm (Unreal: Copy From Vertex Color, scale 20)
        mx = float(os.environ["CLOTH_MAXCM"]); z0 = float(os.environ.get("CLOTH_Z0", "1.57")); zr = float(os.environ.get("CLOTH_ZR", "0.16"))
        t = np.clip((z0 - G[:, 2]) / zr, 0, 1); md = mx * t ** 1.3
        col = np.c_[md / 20.0, np.zeros(len(G)), np.zeros(len(G)), np.ones(len(G))]
        print("cloth max distance: fixed %d, >5 cm %d, max %.1f cm" % ((md == 0).sum(), (md > 5).sum(), md.max()))
    write_skinned_garment(dst, body, G, Fc, UV, np.zeros(len(Fc), np.int32), ["Headscarf"], WI, WV, mesh_name="SK_Marigo_Headscarf", colors=col)
    print("written %s: %d verts, %d tris; head-only verts %d" % (dst, len(G), len(Fc), (wh > 0.999).sum()))
