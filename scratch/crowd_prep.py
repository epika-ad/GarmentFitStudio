"""crowd_prep.py <crowd dir> <name>: for one crowd original (whole person FBX exported from Unreal + its slot0 texture):
  <dir>/<name>/meas.json        head / spine_05 positions in Unreal mesh space (cm)
  <dir>/<name>/cam.json         front portrait camera (Unreal mesh space, 85 cm in front of the face, fov 30)
  <dir>/<name>/head_skin_ue.txt head SKIN vertices (Unreal mesh space, cm): above the neck, skin-coloured (close to the face's own
                                colour), so the hat, hair, moustache and beard are left out -> the conform target
  <dir>/<name>/info.json        skin colour (Lab), facing, height
Fit space -> Unreal mesh space: (x, -y, z) * 100."""
import sys, os, json, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    import cv2
    from garmentfit.io.fbx_read import load_body, load_garment
    d, nm = sys.argv[1:3]; out = os.path.join(d, nm); os.makedirs(out, exist_ok=True)
    f = os.path.join(d, nm + ".fbx"); b = load_body(f); g = load_garment(f)
    bi = {n: i for i, n in enumerate(b.bones)}
    ALIAS = {"head": ("head", "Head"), "neck_01": ("neck_01", "Neck"), "spine_05": ("spine_05", "spine_03", "Spine2")}
    def P(n):
        for a in ALIAS.get(n, (n,)):
            if a in bi: return b.rest[bi[a]][:3, 3]
        raise KeyError(n)
    toU = lambda X: np.c_[X[..., 0], -X[..., 1], X[..., 2]] * 100 if X.ndim > 1 else np.array([X[0], -X[1], X[2]]) * 100
    head, sp5, nk = P("head"), P("spine_05"), P("neck_01")
    V = g.verts; F = g.faces; hz = head[2]
    # facing: the nose is the most forward point of the head region; fit space front = -Y
    hm = (V[:, 2] > hz - 0.02) & (V[:, 2] < hz + 0.10) & (np.abs(V[:, 0] - head[0]) < 0.03)
    front_neg = (head[1] - V[hm, 1].min()) > (V[hm, 1].max() - head[1])
    # skin colour from the face front (cheeks / forehead), then all head triangles close to it in Lab
    tex = cv2.imdecode(np.fromfile(os.path.join(d, nm + "_slot0.png"), np.uint8), 1); H_, W_ = tex.shape[:2]
    m0 = g.mat == 0; cen = V[F].mean(1); cuv = g.uv.mean(1)
    px = np.clip((cuv[:, 0] % 1) * (W_ - 1), 0, W_ - 1).astype(int); py = np.clip((1 - cuv[:, 1] % 1) * (H_ - 1), 0, H_ - 1).astype(int)
    lab = cv2.cvtColor(tex[py, px][None].astype(np.uint8), cv2.COLOR_BGR2LAB)[0].astype(float)
    sgn = -1 if front_neg else 1
    facepatch = m0 & (sgn * (cen[:, 1] - head[1]) > 0.06) & (cen[:, 2] > hz + 0.01) & (cen[:, 2] < hz + 0.07) & (np.abs(cen[:, 0] - head[0]) < 0.045)
    ref = np.median(lab[facepatch], 0)
    # geometric face box: in front of the ears, cheek to cheek, chin to the hat line; dark hair / moustache / beard left out
    dy = sgn * (cen[:, 1] - head[1]); dx = np.abs(cen[:, 0] - head[0]); de = np.linalg.norm(lab - ref, axis=1)
    hreg = m0 & (cen[:, 2] > hz + 0.04) & (cen[:, 2] < hz + 0.15) & (dx < 0.06)
    ni = np.argmax(np.where(hreg, dy, -9)); nose_z = cen[ni, 2]; nose_dy = dy[ni]
    cx = cen[ni, 0]; dx = np.abs(cen[:, 0] - cx)                        # centre line = through the nose tip (head joint may be off-centre)
    print("head joint %.1f cm off the face centre line" % (100 * (head[0] - cx)))
    col = m0 & (dx < 0.02) & (dy > nose_dy - 0.06)
    hatc = col & (cen[:, 2] > nose_z + 0.065) & (de > 45)
    hat_z = cen[hatc, 2].min() - 0.008 if hatc.any() else nose_z + 0.14
    chs = m0 & (dx < 0.025) & (dy > nose_dy - 0.06) & (cen[:, 2] < nose_z - 0.03) & (cen[:, 2] > nose_z - 0.13) & ~(lab[:, 0] < ref[0] - 38)
    chin_z = cen[chs, 2].min() if chs.any() else nose_z - 0.09
    chin_z = max(chin_z, nose_z - 0.11)
    box = m0 & (dy > 0.005) & (dx < 0.078) & (cen[:, 2] > chin_z - 0.005) & (cen[:, 2] < hat_z)
    # moustache zone (just under the nose) and a beard (chin zone not skin-coloured) are left out; elsewhere shading is fine
    mzone = (cen[:, 2] < nose_z - 0.008) & (cen[:, 2] > nose_z - 0.05) & (dx < 0.05)
    must = mzone & (de > 30)
    czone = m0 & (dx < 0.03) & (dy > nose_dy - 0.05) & (cen[:, 2] < nose_z - 0.06) & (cen[:, 2] > nose_z - 0.10)
    bearded = (de[czone] > 45).mean() > 0.7 if czone.any() else False
    skin = box & ~must & ~(bearded & (cen[:, 2] < nose_z - 0.035))
    if bearded: print("beard: chin cut at the mouth")
    print("hat line %.1f cm above the nose tip, chin %.1f cm below" % (100 * (hat_z - nose_z), 100 * (nose_z - chin_z)))
    # keep only the largest connected piece around the face (drops stray skin-coloured bits on hats)
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    _, rep = cKDTree(V).query(V)                                          # weld UV-seam duplicates (same position) for connectivity
    grp = np.arange(len(V)); pairs = cKDTree(V).query_pairs(1e-5, output_type="ndarray")
    for a_, b_ in pairs: grp[max(a_, b_)] = min(grp[a_], grp[b_])
    Fw = grp[F]
    Fs = Fw[skin]; Fs_orig = F[skin]; n = len(V); A = sp.coo_matrix((np.ones(3 * len(Fs)), (np.r_[Fs[:, 0], Fs[:, 1], Fs[:, 2]], np.r_[Fs[:, 1], Fs[:, 2], Fs[:, 0]])), shape=(n, n))
    k_, labv = connected_components(A, directed=False); fl = labv[Fs[:, 0]]; big = np.bincount(fl).argmax(); Fs = Fs_orig[fl == big]
    vs = np.unique(Fs); U = toU(V[vs])
    np.savetxt(os.path.join(out, "head_skin_ue.txt"), U, fmt="%.4f")
    hU, sU = toU(head), toU(sp5)
    json.dump({"bones": {"head": hU.tolist(), "spine_05": sU.tolist()}}, open(os.path.join(out, "meas.json"), "w"), indent=1)
    # camera 85 cm in front of the face at eye height, looking back at it (Unreal: front = +Y when fit front = -Y)
    eye = hU + np.array([0, 0, 9.0]); fy = 1 if front_neg else -1
    json.dump({"posY": {"loc": [eye[0], eye[1] + fy * 85.0, eye[2]], "rot": [0, -90.0 * fy, 0], "fov": 30.0}}, open(os.path.join(out, "cam.json"), "w"), indent=1)
    json.dump(dict(skin_lab=ref.round(1).tolist(), front_ue_plusY=bool(front_neg), height_cm=round(100 * float(np.ptp(V[:, 2])), 1), head_skin_verts=int(len(vs))),
              open(os.path.join(out, "info.json"), "w"), indent=1)
    print(nm, "skin verts", len(vs), "front +Y(UE)", front_neg, "skin Lab", ref.round())
