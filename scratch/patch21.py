p = "garmentfit/core/cleanup.py"; s = open(p, encoding="utf-8").read()
anchor = "def drop_stretched("
new = '''def body_poke_push(G, F, keep, body, margin=0.004, z_span=None, iters=4, log=print):
    """Skin poking through the middle of a large garment triangle (all three corners outside the body, so the per-point
    pass cannot see it; it shows as a hole at knees and elbows). For each skin point, find the closest point on the cloth;
    if that cloth lies under the skin (behind the skin normal), push that triangle's corners out along the skin normal."""
    import trimesh
    from scipy.spatial import cKDTree
    from garmentfit.core.qa import mesh_normals
    BN = mesh_normals(body.verts, body.faces)
    dom = [body.bones[i] for i in body.w_idx[:, 0]]
    skip = np.array([d.startswith(("head", "neck", "hand", "thumb", "index", "middle", "ring", "pinky", "foot", "ball", "FACIAL"))
                     for d in dom])
    sel = ~skip
    if z_span is not None:
        sel &= (body.verts[:, 2] > z_span[0]) & (body.verts[:, 2] < z_span[1])
    bidx = np.where(sel)[0]
    G = G.copy(); Fk = F[keep]; total = 0
    for it in range(iters):
        gt = cKDTree(G[np.unique(Fk)])
        dd, _ = gt.query(body.verts[bidx], distance_upper_bound=0.08)
        cand = bidx[np.isfinite(dd)]
        if len(cand) == 0:
            break
        tm = trimesh.Trimesh(G, Fk, process=False)
        cp, dist, tid = trimesh.proximity.closest_point(tm, body.verts[cand])
        depth = np.sum((body.verts[cand] - cp) * BN[cand], 1)      # > 0: skin is outside the cloth
        bad = (depth > 0.0005) & (dist < 0.05)
        if not bad.any():
            break
        total = max(total, int(bad.sum()))
        hot_pts = Fk[tid[bad]].ravel()
        dvec = np.repeat(BN[cand[bad]] * (depth[bad] + margin)[:, None], 3, axis=0)
        # one push per garment point: the largest
        order = np.argsort(np.linalg.norm(dvec, axis=1))
        push = np.zeros_like(G); push[hot_pts[order]] = dvec[order]
        hot = np.unique(hot_pts)
        Rr = 0.02
        lists = cKDTree(G[hot]).query_ball_point(G, Rr * 1.5)
        disp = np.zeros_like(G)
        for i, l in enumerate(lists):
            if not l:
                continue
            l = np.array(l); dl = np.linalg.norm(G[hot[l]] - G[i], axis=1); w = np.exp(-(dl / Rr) ** 2)
            disp[i] = (w[:, None] * push[hot[l]]).sum(0) / w.sum() * np.exp(-(dl.min() / Rr) ** 2)
        G += disp
    if total:
        log("skin through cloth faces: up to %d skin points, cloth pushed out" % total)
    return G


'''
assert anchor in s; s = s.replace(anchor, new + anchor, 1)
open(p, "w", encoding="utf-8").write(s)
