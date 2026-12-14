"""wrap_skin.py <wrap.npz> <face.fbx> <out.fbx> [texture]: weights for a fitted head wrap: head on top, the face mesh's own neck
weights around the neck, spine/neck/clavicle body weights where it rests on the shoulders; never arms."""
import sys, os, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from scipy.spatial import cKDTree
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.io.fbx_write import write_skinned_garment
    from garmentfit.core.weightrules import remap_to_body, restrict, _sparse, _dense, HEADWEAR_BONES
    src, facef, dst = sys.argv[1:4]; tex = sys.argv[4] if len(sys.argv) > 4 else None
    body = worker.call("load_body", os.environ.get("BODYF") or Library().files("Officials (O06)")["body"]); fv, ff = worker.call("load_face", facef, body)
    FD = remap_to_body(worker.call("load_body", facef), body)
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
    WI, WV = _sparse(D, 6); WI, WV = restrict(body, G, WI, WV, HEADWEAR_BONES)
    mats = Z["mat"].astype(np.int32) if "mat" in Z.files else np.zeros(len(F), np.int32)
    names = [str(n) for n in Z["names"]] if "names" in Z.files else ["HeadWrap"]
    write_skinned_garment(dst, body, G, F, UV, mats, names, WI, WV,
                          textures={"diffuse": tex} if tex else None, mesh_name="SK_HeadWrap")
    print("written", dst, len(G), "verts")
