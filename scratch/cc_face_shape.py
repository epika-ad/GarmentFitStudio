"""cc_face_shape.py <character> <face_dump.json> <out_moves.json>: the Marigo method (mf2.py) for any hero. Each MetaHuman face
point moves toward the nearest point of the character's own Character Creator head skin (eyes, lids, mouth and the neck seam are
kept, interior parts untouched, moves smoothed and capped at 2 cm). Engine units (cm). Prints the widths before / after / CC."""
import sys, json, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from scipy.spatial import cKDTree
    from garmentfit.io import worker
    from garmentfit.library import Library
    name, dumpj, out = sys.argv[1:4]
    cc = Library().files(name)["cc"]; b = worker.call("load_body", cc); g = worker.call("load_garment", cc)
    head_t = np.array([("Skin_Head" in g.material_names[m]) for m in g.mat]); hv = np.unique(g.faces[head_t])
    to_ue = lambda P: np.c_[P[:, 0], -P[:, 1], P[:, 2]] * 100.0          # fit space (m, front -Y) -> engine cm (front +Y)
    H = to_ue(g.verts[hv]); D_ = json.load(open(dumpj)); F = np.array(D_["lods"][0])
    top = F[:, 2].max(); up = F[F[:, 2] > top - 20]; Hu = H[H[:, 2] > H[:, 2].max() - 26]
    t = np.array([0, 0, H[:, 2].max() - top]); t = np.r_[Hu[:, 0].mean() - up[:, 0].mean(), Hu[:, 1].mean() - up[:, 1].mean(), t[2]]
    for _ in range(60):
        dd, j = cKDTree(Hu - t).query(up); k = dd < np.percentile(dd, 80); t = t + (Hu[j[k]] - t - up[k]).mean(0)
    dd, _ = cKDTree(Hu - t).query(up); print("align t", t.round(2), "residual median %.2f cm" % np.median(dd))
    Hs = H - t; bi = {n: i for i, n in enumerate(b.bones)}
    eye = [to_ue(b.rest[bi[n]][:3, 3][None])[0] - t for n in ("CC_Base_L_Eye", "CC_Base_R_Eye") if n in bi]
    d, j = cKDTree(Hs).query(F); D = Hs[j] - F; w = np.ones(len(F))
    zlo = F[:, 2].min(); w *= np.clip((F[:, 2] - (zlo + 5)) / 5, 0, 1)
    for e in eye:
        r = np.linalg.norm(F - e, axis=1); w *= np.clip((r - 2.4) / 1.6, 0, 1)
    fr = F[(np.abs(F[:, 2] - (top - 21)) < 0.6) & (np.abs(F[:, 0] - F[:, 0].mean()) < 1.5)]
    if len(fr):
        mouth = fr[np.argmax(fr[:, 1])] - [0, 1.0, 0]; r = np.linalg.norm(F - mouth, axis=1); w *= np.clip((r - 1.6) / 1.6, 0, 1)
    w[d > 2.5] = 0; D = D * w[:, None]
    nb = cKDTree(F).query(F, k=14)[1]
    for _ in range(3): D = D[nb].mean(1)
    n = np.linalg.norm(D, axis=1); D *= (np.minimum(n, 2.0) / np.maximum(n, 1e-9))[:, None]
    print("eyes found %d; moved %d verts (>1 mm), median %.2f mm, max %.2f cm" % (len(eye), (n > 0.1).sum(), 10 * np.median(n[n > 0.1]) if (n > 0.1).any() else 0, np.linalg.norm(D, axis=1).max()))
    lods = [D.tolist()]
    for L in D_["lods"][1:]:
        _, jj = cKDTree(F).query(np.array(L)); lods.append(D[jj].tolist())
    json.dump(dict(path=D_["path"], lods=lods), open(out, "w"))
    Fn = F + D
    for nm, dz in (("brow", 9), ("cheek", 17), ("mouth", 21), ("jaw", 24)):
        z = top - dz; row = []
        for lab, P in (("CC", Hs), ("before", F), ("after", Fn)):
            s = P[np.abs(P[:, 2] - z) < 0.5]; s = s[s[:, 1] > np.median(s[:, 1]) - 3]; row.append("%s %.1f" % (lab, np.ptp(s[:, 0])))
        print("  %-6s width: %s" % (nm, ", ".join(row)))
