"""Rigid shoes for a GarmentFit result: the garment's shoes are cut off, then each one is fitted to its own foot as one stiff piece
(uniform scale, heel at the heel, sole on the floor, foot weights), and the trouser or robe hem is lowered into the shoe collar."""
from __future__ import annotations

import os

import numpy as np


def reshoe(run_dir, body_path, out_cloth, out_shoes, collar_cm=7.0, room_len_cm=2.5, room_w_cm=1.2, material="", log=print, progress=None, body=None):
    from garmentfit.core import shoefit
    from garmentfit.io import worker
    from garmentfit.io.fbx_write import write_skinned_garment
    step = progress or (lambda f, m: None)
    npz = os.path.join(run_dir, "debug_fit.npz")
    if not os.path.isfile(npz):
        raise ValueError("%s has no debug_fit.npz: choose the output folder of a garment fit." % run_dir)
    d = np.load(npz, allow_pickle=True)
    step(0.1, "Reading the body"); body = body or worker.call("load_body", body_path)
    A, GR, F, keep, uv, TI, TW = d["aligned"], d["GR"], d["F"], d["keep"], d["uv"], d["TI"], d["TW"]
    if "mat" in d.files and "material_names" in d.files and not material:
        M = np.asarray(d["mat"]); names = [str(x) for x in d["material_names"]]
    else:
        M = np.zeros(len(F), int); names = [material or "Garment"]
    collar = float(collar_cm) / 100
    shoe_t = shoefit.split_shoes(A, F, collar)
    cloth_t = keep & ~shoe_t
    GR = GR.copy(); sv = np.unique(F[shoe_t]); Vout, Fout, UVout, Mout = [], [], [], []; off = 0; info = {}
    step(0.3, "Fitting each shoe to its foot")
    for side, sgn in (("l", 1), ("r", -1)):   # MetaHuman left foot is +X
        vs = sv[A[sv, 0] * sgn > 0]
        if len(vs) < 10:
            raise ValueError("No %s shoe below %.0f cm in this garment." % ("left" if side == "l" else "right", collar_cm))
        rm = -np.ones(len(A), int); rm[vs] = np.arange(len(vs))
        tri = shoe_t & (rm[F] >= 0).all(1)
        ff = shoefit.foot_frame(body, side); P, s = shoefit.fit_shoe(A[vs], ff, room_len=room_len_cm / 100, room_w=room_w_cm / 100)
        log("shoe %s: %d verts, uniform scale %.3f, foot length %.1f cm width %.1f cm" % (side, len(vs), s, 100 * ff["len"], 100 * ff["width"]))
        info["scale_" + side] = round(s, 3); info["foot_len_cm_" + side] = round(100 * ff["len"], 1)
        Vout.append(P); Fout.append(rm[F[tri]] + off); UVout.append(uv[tri]); Mout.append(M[tri]); off += len(vs)
        # trouser leg of this side: lower its last 12 cm so the hem goes into the shoe collar (no see-through gap)
        top = P[:, 2].max(); cv = np.unique(F[cloth_t]); cv = cv[(GR[cv, 0] * sgn > 0.02) & (GR[cv, 2] < top + 0.20)]
        legs = cv[np.linalg.norm(GR[cv, :2] - P[:, :2].mean(0), axis=1) < 0.12]
        if len(legs):
            hem = np.percentile(GR[legs, 2], 5); gap = hem - (top - 0.02)
            if gap > 0:
                w = np.clip(1 - (GR[legs, 2] - hem) / 0.12, 0, 1); GR[legs, 2] = np.maximum(GR[legs, 2] - gap * w, top - 0.03)
                log("hem %s: lowered %.1f cm into the shoe" % (side, 100 * gap)); info["hem_lowered_cm_" + side] = round(100 * gap, 1)
    step(0.7, "Writing the FBX files")
    for p in (out_cloth, out_shoes):
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    write_skinned_garment(out_cloth, body, GR, F[cloth_t], uv[cloth_t], M[cloth_t], names, TI, TW, mesh_name="SK_Cloth")
    V = np.vstack(Vout); FF = np.vstack(Fout); UV = np.vstack(UVout); MM = np.concatenate(Mout); WI, WV = shoefit.foot_weights(V, body)
    write_skinned_garment(out_shoes, body, V, FF, UV, MM, names, WI, WV, mesh_name="SK_Shoes")
    log("wrote %s and %s" % (out_cloth, out_shoes))
    return dict(body=body, cloth=dict(V=GR, F=F[cloth_t], uv=uv[cloth_t], mat=M[cloth_t], WI=TI, WV=TW),
                shoes=dict(V=V, F=FF, uv=UV, mat=MM, WI=WI, WV=WV), info=info)
