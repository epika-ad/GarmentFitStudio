import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    c = worker.call("load_body", "output/dom_cross/cross2.fbx"); g = worker.call("load_garment", "output/dom_cross/cross2.fbx")
    print("verts", len(c.verts), "bones used", sorted({c.bones[i] for i in np.unique(c.w_idx[c.w_val > 0.01])}), "mats", g.material_names)
    E = np.vstack([c.faces[:, [0, 1]], c.faces[:, [1, 2]], c.faces[:, [2, 0]]]); A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(c.verts),) * 2)
    n, lab = connected_components(A, directed=False); sizes = np.bincount(lab)
    print("components", n, "largest", sorted(sizes)[-6:])
    dom = np.array(c.bones)[np.argmax(np.where(c.w_idx >= 0, c.w_val, -1), 1) if False else c.w_idx[np.arange(len(c.w_idx)), np.argmax(c.w_val, 1)]]
    for b in np.unique(dom):
        m = dom == b; print("  %-16s %6d verts  z %.3f..%.3f  y %.3f..%.3f" % (b, m.sum(), c.verts[m, 2].min(), c.verts[m, 2].max(), c.verts[m, 1].min(), c.verts[m, 1].max()))
    body = worker.call("load_body", Library().files("Dom Kacorri")["body"]); bi = {n: i for i, n in enumerate(body.bones)}
    for b in ("spine_04", "spine_05", "neck_01"): print(b, body.rest[bi[b]][:3, 3].round(3))
