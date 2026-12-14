import sys, numpy as np
sys.path.insert(0, ".")
def main():
    from garmentfit.io import worker
    from garmentfit.ops.checks import remap_weights
    from garmentfit.core import weightrules as wr
    W = "../Handover_2026-11-10/work/"
    for tag, body, cloth in [("marigo", W + "mh_marigo/final_body.fbx", W + "mh_marigo/fit/marigo_outfit/marigo_outfit_outfit.fbx"),
                             ("luigj", W + "mh_luigj2/final_body.fbx", W + "mh_luigj2/luigj_outfit_final.fbx"),
                             ("isa", W + "mh_isa2/final_body.fbx", W + "mh_isa2/isa_outfit_final.fbx")]:
        b = worker.call("load_body", body); c = worker.call("load_body", cloth)
        WI, WV, miss = remap_weights(c, b)
        n0, p0 = wr.drag(b, c.verts, WI, WV)
        WI2, WV2, info = wr.arm_guard(b, c.verts, c.faces, WI, WV, log=print)
        ok = wr.arm_mask(b, c.verts, c.faces)
        n1, p1 = wr.drag(b, c.verts, WI2, WV2, ok)
        ch = np.abs(wr._dense(WI2, WV2, len(b.bones)) - wr._dense(WI, WV, len(b.bones))).sum(1) > 0.01
        print(tag, info, "drag before %d (%.2f%%) after %d; changed verts %d of %d" % (n0, p0, n1, ch.sum(), len(ch)), flush=True)
if __name__ == "__main__":
    main()
