import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.ops.checks import remap_weights
    from garmentfit.core import weightrules as wr
    W = "../Handover_2026-11-10/work/"
    for tag, body, cloth in [("isa", W + "mh_isa2/final_body.fbx", W + "mh_isa2/isa_outfit_final.fbx"), ("luigj", W + "mh_luigj2/final_body.fbx", W + "mh_luigj2/luigj_outfit_final.fbx")]:
        b = worker.call("load_body", body); c = worker.call("load_body", cloth)
        WI, WV, miss = remap_weights(c, b); print(tag, "missing", miss[:10], "verts", len(c.verts), "faces", len(c.faces))
        D = wr._dense(WI, WV, len(b.bones)); tot = D.sum(0); o = np.argsort(-tot)[:15]
        print([(b.bones[i], int(tot[i])) for i in o])
        arm_b = np.array([wr.is_arm(n) for n in b.bones]); print("arm bones:", [n for n in b.bones if wr.is_arm(n)][:12], "...", arm_b.sum())
        dom = wr.dominant(b); print("body verts arm-dominant", arm_b[dom].sum(), "of", len(dom))
        am = wr.arm_mask(b, c.verts, c.faces); has = (D[:, arm_b] > 1e-4).any(1)
        print("has arm", has.sum(), "mask", am.sum(), "z of stripped (median)", np.median(c.verts[has & ~am, 2]).round(3), "x", np.percentile(np.abs(c.verts[has & ~am, 0]), [10, 50, 90]).round(3))
