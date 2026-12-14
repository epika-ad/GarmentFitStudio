import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.core.weightrules import dominant
    b = worker.call("load_body", "input/newpeople/Malo_61_body.fbx"); dom = np.array([b.bones[i] for i in dominant(b)]).astype(str)
    top = b.verts[b.verts[:, 2] > b.verts[:, 2].max() - 0.02].mean(0); r = np.linalg.norm((b.verts - top)[:, :2], axis=1)
    up = b.verts[:, 2] > top[2] - 0.15
    import collections; print(collections.Counter(dom[up]).most_common(12))
    hs = np.array([d.startswith(("head", "neck", "FACIAL")) for d in dom]); print("head/neck-dominant verts", hs.sum(), "r cm", (100 * np.percentile(r[hs], [0, 50, 90, 100])).round(1) if hs.any() else "-")
