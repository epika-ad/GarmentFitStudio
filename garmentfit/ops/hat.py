"""Hat fitter: uniform scale only, seated on the hat line (or kept exactly as it sat on its source head), lifted clear of the
scalp and hair, skinned 100 % to the head bone."""
from __future__ import annotations

import json
import os

import numpy as np


def select(g, mats):
    """Only the triangles of the given material slots (a hat inside a full-character file)."""
    if not mats:
        return g.verts, g.faces, g.uv, g.mat, g.material_names
    ids = [g.material_names.index(m) for m in mats if m in g.material_names]
    if not ids:
        raise ValueError("None of %s in %s (it has %s)." % (mats, os.path.basename(g.path), g.material_names))
    keep = np.isin(g.mat, ids); F = g.faces[keep]; used = np.unique(F); rm = -np.ones(len(g.verts), int); rm[used] = np.arange(len(used))
    names = [g.material_names[i] for i in sorted(set(g.mat[keep]))]; mr = {m: i for i, m in enumerate(sorted(set(g.mat[keep])))}
    return g.verts[used], rm[F], g.uv[keep], np.array([mr[m] for m in g.mat[keep]]), names


def fit_hat(hat_path, face_path, body_path, out_path, hat_mats=None, source_head=None, source_head_mats=None, hair=None, margin_mm=3.0,
            hair_margin_mm=2.0, mode="auto", hat_front=(0, -1, 0), log=print, progress=None):
    from garmentfit.core import hatfit
    from garmentfit.io import worker
    from garmentfit.io.fbx_write import write_skinned_garment
    step = progress or (lambda f, m: None)
    step(0.05, "Reading the hat"); hat = worker.call("load_garment", hat_path)
    step(0.15, "Reading the head"); face = worker.call("load_body", face_path)
    step(0.25, "Reading the body"); body = worker.call("load_body", body_path)
    HV, HF, HUV, HM, HN = select(hat, hat_mats or None)
    mode = mode if mode != "auto" else ("transfer" if source_head else "seat")
    step(0.40, "Placing the hat (%s)" % mode)
    if mode == "transfer":
        if not source_head:
            raise ValueError("Transfer mode needs the source head file (the head the hat was made on).")
        src = worker.call("load_garment", source_head)
        SV, SF, *_ = select(src, source_head_mats or None)
        V, info = hatfit.transfer(HV, SV, face.verts, src_F=SF, dst_F=face.faces)
    else:
        V, info = hatfit.seat(HV, face.verts, margin=margin_mm / 1000, hat_front=[float(x) for x in hat_front], dst_F=face.faces)
    hairP = None
    if hair:
        step(0.55, "Reading the hair"); hairP = worker.call("load_garment", hair).verts
    step(0.65, "Lifting clear of the scalp")
    headP = hatfit.surface_points(face.verts, face.faces, zmin=face.verts[:, 2].max() - 0.30)
    if mode == "transfer":
        srcP = hatfit.surface_points(SV, SF, zmin=SV[:, 2].max() - 0.30)
        V, lift, bad = hatfit.settle_on_source(V, HF, srcP, headP, info, hairP, margin=margin_mm / 1000, hair_margin=hair_margin_mm / 1000)
    else:
        V, lift, bad = hatfit.settle(V, HF, headP, info["dst"], hairP, margin=margin_mm / 1000, hair_margin=hair_margin_mm / 1000)
    g50, g90 = hatfit.rim_gap(V, HF, headP, info["dst"])
    wi, wv = hatfit.head_weights(len(V), body.bones)
    step(0.85, "Writing the FBX")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    write_skinned_garment(out_path, body, V, HF, HUV, HM, HN, wi, wv, mesh_name="SK_Hat")
    rep = {"mode": mode, "scale_uniform": round(info["scale"], 4), "lift_mm": round(1000 * lift, 1), "pokes_left": int(bad),
           "rim_gap_mm_median": round(1000 * g50, 1), "rim_gap_mm_p90": round(1000 * g90, 1),
           "pokes_percent": round(100.0 * bad / max(1, len(headP)), 2), "scalp_points": int(len(headP)),
           "head_size_cm": [round(200 * info["dst"]["a"], 1), round(200 * info["dst"]["b"], 1)], "materials": HN}
    json.dump(rep, open(out_path + ".json", "w"), indent=1)
    log(json.dumps(rep))
    ok = rep["pokes_percent"] < 1.0 and g50 < 0.015          # sampled scalp points still above the hat's underside; 0.6 % on Isa's approved qeleshe
    return dict(ok=ok, report=rep, V=V, F=HF, uv=HUV, mat=HM, materials=HN, WI=wi, WV=wv, body=body, face=face, textures=hat.textures)
