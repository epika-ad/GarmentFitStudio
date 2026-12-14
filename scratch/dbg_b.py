import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.core import weightrules as wr
    b = worker.call("load_body", "../Handover_2026-11-10/work/mh_luigj2/final_body.fbx")
    dom = wr.dominant(b); names = np.array(b.bones)[dom]
    print("verts", len(b.verts), "z range", b.verts[:, 2].min().round(2), b.verts[:, 2].max().round(2), "bones", len(b.bones))
    from collections import Counter
    for n, k in Counter(names).most_common(25):
        m = names == n; print("%-28s %5d  x %.2f..%.2f z %.2f..%.2f" % (n, k, b.verts[m, 0].min(), b.verts[m, 0].max(), b.verts[m, 2].min(), b.verts[m, 2].max()))
