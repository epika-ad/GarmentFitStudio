"""crowd_headpiece.py <crowd dir> <name> <MH face fbx> <MH body fbx> <out dir>
12 Nov: the original crowd character's own hat / head wrap / headscarf, carried onto its MetaHuman (shape kept):
  - head piece = triangles above the neck that are not skin (colour far from the face's own colour), outside the face box, not the
    moustache / beard zone (the MetaHuman's grooms replace those) and not the eyes (other material slots)
  - placed by the nose tip and the crown (the MetaHuman head was conformed to this head, so only a translation + one uniform scale)
  - written as wrap.npz (G, F, uv, mat, names) + the slot-0 texture, for wrap_skin.py / tuck_face.py
Skip with NOHAT=1 for bare-headed characters."""
import sys, os, json, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    import cv2, shutil
    from scipy.spatial import cKDTree
    from garmentfit.io import worker
    d, nm, mhf, mhb, out = sys.argv[1:6]; os.makedirs(os.path.join(out, "textures"), exist_ok=True)
    g = worker.call("load_garment", os.path.join(d, nm + ".fbx")); b = worker.call("load_body", os.path.join(d, nm + ".fbx"))
    body = worker.call("load_body", mhb); fv, _ = worker.call("load_face", mhf, body)
    bi = {n: i for i, n in enumerate(b.bones)}
    def P(*ns):
        for n in ns:
            if n in bi: return b.rest[bi[n]][:3, 3]
    nk = P("neck_01", "Neck"); V, F = g.verts, g.faces; cen = V[F].mean(1)
    U = np.loadtxt(os.path.join(d, nm, "head_skin_ue.txt")); sk = np.c_[U[:, 0], -U[:, 1], U[:, 2]] / 100
    nose_o = sk[np.argmin(sk[:, 1])]
    tex = cv2.imdecode(np.fromfile(os.path.join(d, nm + "_slot0.png"), np.uint8), 1); H_, W_ = tex.shape[:2]
    cuv = g.uv.mean(1); px = np.clip((cuv[:, 0] % 1) * (W_ - 1), 0, W_ - 1).astype(int); py = np.clip((1 - cuv[:, 1] % 1) * (H_ - 1), 0, H_ - 1).astype(int)
    lab = cv2.cvtColor(tex[py, px][None].astype(np.uint8), cv2.COLOR_BGR2LAB)[0].astype(float)
    ref = np.array(json.load(open(os.path.join(d, nm, "info.json")))["skin_lab"])
    de = np.linalg.norm(lab - ref, axis=1)
    m0 = g.mat == 0
    # skin triangles (any vertex of the picked head skin), the face box and the moustache / beard zone are excluded
    _, j = cKDTree(sk).query(V); onskin = (np.linalg.norm(V - sk[j], axis=1) < 1e-4)[F].any(1)
    dx = np.abs(cen[:, 0] - nose_o[0]); front = cen[:, 1] < nose_o[1] + 0.07
    mouth = front & (dx < 0.06) & (cen[:, 2] < nose_o[2] - 0.005) & (cen[:, 2] > nose_o[2] - 0.13)
    hp = m0 & (cen[:, 2] > nose_o[2] + float(os.environ.get("HAT_MINZ", "0.075"))) & ~onskin & (de > float(os.environ.get("HAT_DE", "28"))) & ~mouth
    # largest connected pieces only (drops stray non-skin flecks on the face): keep components with >= 3% of the head piece
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    Fh = F[hp]; n = len(V)
    A = sp.coo_matrix((np.ones(3 * len(Fh)), (np.r_[Fh[:, 0], Fh[:, 1], Fh[:, 2]], np.r_[Fh[:, 1], Fh[:, 2], Fh[:, 0]])), shape=(n, n))
    _, lv = connected_components(A, directed=False); fl = lv[Fh[:, 0]]; cnt = np.bincount(fl); keep = cnt[fl] >= max(30, 0.03 * len(Fh))
    Fh = Fh[keep]; UVh = g.uv[hp][keep]
    # place: nose tip to nose tip, uniform scale from the head height (nose -> crown)
    m_ = np.abs(fv[:, 0] - fv[:, 0].mean()) < 0.02; nose_m = fv[m_][np.argmin(fv[m_, 1])]
    s = float((fv[:, 2].max() - nose_m[2]) / max(sk[:, 2].max() - nose_o[2], 1e-3)) if sk[:, 2].max() > nose_o[2] + 0.04 else 1.0
    s = float(os.environ.get("HAT_SCALE", "1.0"))   # the MetaHuman head was conformed to this head: same size
    used = np.unique(Fh); remap = -np.ones(n, int); remap[used] = np.arange(len(used))
    G = (V[used] - nose_o) * s + nose_m; Fn = remap[Fh]
    np.savez(os.path.join(out, "wrap.npz"), G=G, F=Fn, uv=UVh, mat=np.zeros(len(Fn), np.int32), names=np.array(["HeadPiece"]))
    shutil.copy(os.path.join(d, nm + "_slot0.png"), os.path.join(out, "textures", os.path.basename(os.path.normpath(out)) + "_D.png"))
    print("head piece %s: %d triangles, scale %.3f, top %.1f cm above the nose" % (nm, len(Fn), s, 100 * (G[:, 2].max() - nose_m[2])))
