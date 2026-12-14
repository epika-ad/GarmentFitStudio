import sys, os, glob, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.core.weightrules import dominant
    import trimesh
    f = Library().files("Officials (O06)"); body = worker.call("load_body", f["body"])
    run = sys.argv[1]; z = np.load(os.path.join(run, "debug_fit.npz")); G = z["GR"]; F = z["F"][z["keep"]]
    hb = worker.call("load_body", glob.glob(os.path.join(run, "*_body_hidden.fbx"))[0])
    # visible body vertices that lie inside the garment's torso span and are NOT covered: where are they
    tm = trimesh.Trimesh(G, F, process=False)
    from garmentfit.core import qa
    N = qa.mesh_normals(hb.verts, hb.faces)
    hit = tm.ray.intersects_any(hb.verts + N * 0.0005, N)
    bn = np.array(hb.bones)[dominant(hb)]
    m = ~hit & (hb.verts[:, 2] > 0.9) & (hb.verts[:, 2] < 1.45) & ~np.array([b.startswith(("hand", "lowerarm", "thumb", "index", "middle", "ring", "pinky", "head", "neck")) for b in bn])
    print("visible torso skin points with no cloth over them:", m.sum())
    for b in np.unique(bn[m]): print("  ", b, (bn[m] == b).sum(), "z", np.round(np.median(hb.verts[m & (bn == b), 2]), 3), "y", np.round(np.median(hb.verts[m & (bn == b), 1]), 3))
