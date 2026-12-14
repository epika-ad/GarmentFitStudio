"""wrap_skin.py <wrap.npz> <face.fbx> <out.fbx> [texture]: weights for a fitted head wrap: head on top, the face mesh's own neck
weights around the neck, spine/neck/clavicle body weights where it rests on the shoulders; never arms."""
import sys, os, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from scipy.spatial import cKDTree
    from garmentfit.io.fbx_read import load_body as _lb, load_face as _lf
    from garmentfit.library import Library
    from garmentfit.io.fbx_write import write_skinned_garment
    from garmentfit.core.weightrules import remap_to_body, restrict, _sparse, _dense, HEADWEAR_BONES
    src, facef, dst = sys.argv[1:4]; tex = sys.argv[4] if len(sys.argv) > 4 else None
    body = _lb(os.environ["BODYF"]); fv, ff = _lf(facef, body)
    FD = remap_to_body(_lb(facef), body)
    Z = np.load(src); G, F, UV = Z["G"], Z["F"], Z["uv"]
    bix = {n: i for i, n in enumerate(body.bones)}; zn = body.rest[bix["neck_01"]][2, 3]; zh = body.rest[bix["head"]][2, 3]
    nb = len(body.bones); D = np.zeros((len(G), nb), np.float32)
    # 1) face-mesh skin weights by nearest face point (neck skin -> neck bones, skull -> head)
    _, j = cKDTree(fv).query(G); D += FD[j]
    # 2) below the neck base: the body's own shoulder skin
    bw = _dense(body.w_idx, body.w_val, nb); _, jb = cKDTree(body.verts).query(G)
    t = np.clip((zn + 0.02 - G[:, 2]) / 0.06, 0, 1)[:, None]; D = D * (1 - t) + bw[jb] * t
    # 3) the crown and everything above the ears: rigid with the head
    hcap = np.clip((G[:, 2] - (zh + 0.02)) / 0.04, 0, 1)[:, None]; D = D * (1 - hcap); D[:, bix["head"]] += hcap[:, 0]
    D /= D.sum(1, keepdims=True) + 1e-9
    if os.environ.get("WSMOOTH"):   # 16 Nov (shami): smooth the weights over the cloth so head turns don't crease it at the neck
        import scipy.sparse as sp_
        E_ = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); A_ = sp_.coo_matrix((np.ones(2 * len(E_)), (np.r_[E_[:, 0], E_[:, 1]], np.r_[E_[:, 1], E_[:, 0]])), shape=(len(G), len(G))).tocsr(); A_.data[:] = 1
        deg_ = np.asarray(A_.sum(1)).ravel() + 1e-9; cap_ = hcap[:, 0] > 0.999
        for _ in range(int(os.environ["WSMOOTH"])):
            Dn_ = (A_ @ D) / deg_[:, None]; D[~cap_] = 0.5 * D[~cap_] + 0.5 * Dn_[~cap_]
        D /= D.sum(1, keepdims=True) + 1e-9
    WI, WV = _sparse(D, 6); WI, WV = restrict(body, G, WI, WV, HEADWEAR_BONES)
    mats = Z["mat"].astype(np.int32) if "mat" in Z.files else np.zeros(len(F), np.int32)
    names = [str(n) for n in Z["names"]] if "names" in Z.files else [os.environ.get("MATNAME", "HeadWrap")]
    write_skinned_garment(dst, body, G, F, UV, mats, names, WI, WV,
                          textures={"diffuse": tex} if tex else None, mesh_name=os.environ.get("MESHNAME", "SK_HeadWrap"))
    print("written", dst, len(G), "verts")
