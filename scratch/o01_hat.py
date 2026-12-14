import sys, os, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.io.fbx_write import write_skinned_garment
    from garmentfit.ops.checks import remap_weights
    from garmentfit.core.wrapfit import fit_cap
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png
    D = "output/o01_hat/"; body = worker.call("load_body", Library().files("Officials (O06)")["body"])
    fv, ff = worker.call("load_face", "output/faces/O01_face.fbx", body)
    pb = worker.call("load_body", D + "fustanella_o01.fbx"); pg = worker.call("load_garment", D + "fustanella_o01.fbx")
    print("skinned verts", len(pb.verts), "garment verts", len(pg.verts), "mats", pb.material_names, pg.material_names, "max diff", np.abs(pb.verts - pg.verts).max() if len(pb.verts) == len(pg.verts) else "n/a")
    WI, WV, miss = remap_weights(pb, body)
    hm = pg.material_names.index("M_Qeleshe_Felt"); hat_t = pg.mat == hm
    bix = {n: i for i, n in enumerate(body.bones)}; hj = body.rest[bix["head"]][:3, 3]
    # the hat on its own: its triangles, re-indexed
    used = np.unique(pg.faces[hat_t]); rm = -np.ones(len(pg.verts), int); rm[used] = np.arange(len(used))
    HV = pg.verts[used]; HF = rm[pg.faces[hat_t]]; HUV = pg.uv[hat_t]
    print("hat: %d verts, z %.3f..%.3f (head joint %.3f, skull top %.3f)" % (len(HV), HV[:, 2].min(), HV[:, 2].max(), hj[2], fv[:, 2].max()))
    G, info = fit_cap(HV, HF, fv, hj)
    wi = np.full((len(G), 4), -1, np.int32); wv = np.zeros((len(G), 4), np.float32); wi[:, 0] = bix["head"]; wv[:, 0] = 1
    write_skinned_garment(D + "O01_Qeleshe.fbx", body, G, HF, HUV, np.zeros(len(HF), np.int32), ["M_Qeleshe_Felt"], wi, wv, mesh_name="SK_O01_Qeleshe")
    # the outfit without the hat (shape, weights and material slots unchanged)
    keep = ~hat_t; used2 = np.unique(pg.faces[keep]); rm2 = -np.ones(len(pg.verts), int); rm2[used2] = np.arange(len(used2))
    names = [n for i, n in enumerate(pg.material_names) if i != hm]; mmap = {i: k for k, i in enumerate([i for i in range(len(pg.material_names)) if i != hm])}
    write_skinned_garment(D + "O01_Fustanella_NoHat.fbx", body, pg.verts[used2], rm2[pg.faces[keep]], pg.uv[keep], np.array([mmap[m] for m in pg.mat[keep]]), names,
                          WI[used2], WV[used2], mesh_name="SK_O01_Fustanella_NoHat")
    R = get_renderer(); R.clear_items(); R.add(fv, ff, color=(0.74, 0.56, 0.45)); R.add(G, HF, color=(0.92, 0.91, 0.86)); R.add(HV, HF, color=(0.9, 0.3, 0.3))
    save_png(D + "cap.png", sheet([R.shot(v, center=np.array([0, 0, hj[2] + 0.05]), half_h=0.16) for v in ("front", "side", "back")], label="new (white) vs old (red) " + str(info)))
