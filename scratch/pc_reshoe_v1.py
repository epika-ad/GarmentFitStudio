"""Replace the shoes of a GarmentFit result with rigid, foot-fitted shoes (garmentfit.core.shoefit).
usage: pc_reshoe.py <run dir with debug_fit.npz> <body.fbx> <out cloth.fbx> <out shoes.fbx> <material name> [collar_cm=7]"""
import sys, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.io.fbx_write import write_skinned_garment
from garmentfit.core import shoefit
if __name__ == "__main__":
    run, bodyf, outc, outs, mat = sys.argv[1:6]; collar = float(sys.argv[6]) / 100 if len(sys.argv) > 6 else 0.07
    d = np.load(run + "/debug_fit.npz", allow_pickle=True); body = worker.call("load_body", bodyf)
    A, GR, F, keep, uv, TI, TW = d["aligned"], d["GR"], d["F"], d["keep"], d["uv"], d["TI"], d["TW"]
    shoe_t = shoefit.split_shoes(A, F, collar)
    cloth_t = keep & ~shoe_t
    M = np.zeros(len(F), int)
    GR = GR.copy(); shoes_fit = {}
    sv = np.unique(F[shoe_t]); SV, SF_all, SUV = [], [], []
    allP = A.copy(); off = 0; Vout = []; Fout = []; UVout = []
    for side, sgn in (("l", 1), ("r", -1)):   # MetaHuman left foot is +X
        vs = sv[A[sv, 0] * sgn > 0]; rm = -np.ones(len(A), int); rm[vs] = np.arange(len(vs))
        tri = shoe_t & (rm[F] >= 0).all(1)
        ff = shoefit.foot_frame(body, side); P, s = shoefit.fit_shoe(A[vs], ff)
        print("shoe %s: %d verts, uniform scale %.3f, foot length %.1f cm width %.1f cm" % (side, len(vs), s, 100 * ff["len"], 100 * ff["width"]))
        Vout.append(P); Fout.append(rm[F[tri]] + off); UVout.append(uv[tri]); off += len(vs); shoes_fit[side] = P
        # trouser leg of this side: lower its last 12 cm so the hem goes 1.5 cm into the shoe collar (no see-through gap)
        top = P[:, 2].max(); cv = np.unique(F[cloth_t]); cv = cv[(GR[cv, 0] * sgn > 0.02) & (GR[cv, 2] < top + 0.20)]
        legs = cv[np.linalg.norm(GR[cv, :2] - P[:, :2].mean(0), axis=1) < 0.12]
        if len(legs):
            hem = np.percentile(GR[legs, 2], 5); gap = hem - (top - 0.02)
            if gap > 0:
                w = np.clip(1 - (GR[legs, 2] - hem) / 0.12, 0, 1); GR[legs, 2] = np.maximum(GR[legs, 2] - gap * w, top - 0.03)
                print("trouser %s: hem lowered %.1f cm into the shoe" % (side, 100 * gap))
    write_skinned_garment(outc, body, GR, F[cloth_t], uv[cloth_t], M[cloth_t], [mat], TI, TW, mesh_name="SK_Cassock")
    V = np.vstack(Vout); FF = np.vstack(Fout); UV = np.vstack(UVout); WI, WV = shoefit.foot_weights(V, body)
    write_skinned_garment(outs, body, V, FF, UV, np.zeros(len(FF), int), [mat], WI, WV, mesh_name="SK_Shoes")
    print("wrote", outc, outs)
