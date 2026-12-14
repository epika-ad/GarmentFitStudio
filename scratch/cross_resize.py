"""Smaller pectoral cross on Dom: the pendant (pectoral_pivot points) is scaled about its top loop; the chain is untouched; the
pendant is then moved straight out (toward the front) if it would sink into the cassock. Writes per-LOD engine moves."""
import sys, json, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from scipy.spatial import cKDTree
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.core import uepose
    import trimesh
    s = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6
    body = worker.call("load_body", Library().files("Dom Kacorri")["body"])
    c = worker.call("load_body", "output/dom_cross/cross2.fbx"); o = worker.call("load_body", "output/dom_cross/dom_outfit.fbx")
    pid = c.bones.index("pectoral_pivot"); dom = c.w_idx[np.arange(len(c.w_idx)), np.argmax(c.w_val, 1)]; pend = dom == pid
    P = c.verts.copy(); top = P[pend][P[pend][:, 2] > P[pend][:, 2].max() - 0.01].mean(0)
    P[pend] = top + (P[pend] - top) * s
    # stay outside the cassock: nearest cassock point and its outward normal; push the whole pendant forward (-Y) if needed
    tm = trimesh.Trimesh(o.verts, o.faces, process=False); cp, d, tri = trimesh.proximity.closest_point(tm, P[pend][::5])
    side = np.einsum("ij,ij->i", P[pend][::5] - cp, tm.face_normals[tri]); need = max(0.0, 0.004 - side.min())
    P[pend] += np.array([0, -need, 0])
    mv = P - c.verts
    print("pendant %d verts, top %s, new z %.3f..%.3f (was %.3f..%.3f), pushed forward %.1f mm" % (pend.sum(), top.round(3), P[pend][:, 2].min(), P[pend][:, 2].max(), c.verts[pend][:, 2].min(), c.verts[pend][:, 2].max(), 1000 * need))
    # engine LODs: the cross is skinned to the body skeleton, so engine component space = body space (uepose map)
    J = json.load(open("output/pilot/o10_pose.json")); ref_l = J["ref_local"]; ref = {}
    def comp(n):
        if n in ref: return ref[n]
        M = uepose._m(ref_l[n]["t"]); p = ref_l[n]["parent"]; ref[n] = (comp(p) @ M) if p in ref_l else M; return ref[n]
    D = json.load(open("output/dom_cross/cross_dump.json")); L0 = np.array(D["lods"][0])
    # register engine LOD0 to the FBX points (ICP, same mesh)
    A = np.diag([0.01, -0.01, 0.01]); X0 = L0 @ A.T; T = c.verts.mean(0) - X0.mean(0); Rr = np.eye(3); qt = cKDTree(c.verts)
    for _ in range(60):
        X = X0 @ Rr.T + T; dd, j = qt.query(X); Y = c.verts[j]; mx, my = X.mean(0), Y.mean(0)
        U_, S_, Vt_ = np.linalg.svd((Y - my).T @ (X - mx)); dfix = np.diag([1, 1, np.sign(np.linalg.det(U_ @ Vt_))]); R2 = U_ @ dfix @ Vt_
        t2 = my - R2 @ mx; Rr = R2 @ Rr; T = R2 @ T + t2
    print("ICP: median %.2f mm, 99%% %.2f mm" % (1000 * np.median(dd), 1000 * np.percentile(dd, 99)))
    Bk = np.linalg.inv(Rr @ A); lods = []
    for L in D["lods"]:
        X = np.array(L) @ (Rr @ A).T + T; dd, j = qt.query(X); print("lod %d verts, nearest %.2f mm max %.2f" % (len(X), 1000 * np.median(dd), 1000 * dd.max()))
        lods.append((mv[j] @ Bk.T).tolist())
    json.dump(dict(path=D["path"], lods=lods), open("output/dom_cross/cross_moves.json", "w")); print("written")
