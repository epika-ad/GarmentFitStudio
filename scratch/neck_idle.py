import sys, os, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.core import qa, uepose
    from garmentfit.core.weightrules import remap_to_body, _sparse
    f = Library().files("Officials (O06)"); body = worker.call("load_body", f["body"]); fv, ff = worker.call("load_face", f["face"], body)
    fb = worker.call("load_body", f["face"]); FD = remap_to_body(fb, body); FWI, FWV = _sparse(FD, 8)
    Dm, info = uepose.load(sys.argv[2], body); print("pose map", info)
    z = np.load(sys.argv[1]); G = z["GR"]; F = z["F"][z["keep"]]; TI, TW = z["TI"], z["TW"]
    for tag, D in (("rest", np.tile(np.eye(4), (len(body.bones), 1, 1))), ("idle", Dm)):
        G2 = qa.skin(D, G, TI, TW); S2 = qa.skin(D, fv, FWI, FWV)
        # neck skin points poking out through the cloth: skin point, nearest cloth point, cloth normal pointing away from the neck axis
        import trimesh
        tm = trimesh.Trimesh(G2, F, process=False)
        bix = {n: i for i, n in enumerate(body.bones)}
        n1 = (D[bix["neck_01"]] @ np.r_[body.rest[bix["neck_01"]][:3, 3], 1])[:3]
        sel = (S2[:, 2] < n1[2] + 0.09) & (S2[:, 2] > n1[2] - 0.03) & (np.linalg.norm(S2[:, :2] - n1[:2], axis=1) < 0.11)
        P = S2[sel]; out = P - n1; out[:, 2] = 0; out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        # ray from the neck axis outward through the skin point: count cloth hits before the skin = skin is outside that cloth
        org = np.c_[np.full(len(P), n1[0]), np.full(len(P), n1[1]), P[:, 2]]
        locs, ri, _ = tm.ray.intersects_location(org, out, multiple_hits=True)
        dist_skin = np.linalg.norm(P - org, axis=1)
        outside = np.zeros(len(P), bool)
        if len(ri):
            dh = np.linalg.norm(locs - org[ri], axis=1)
            hits_after = np.zeros(len(P), int); np.add.at(hits_after, ri, (dh > dist_skin[ri] + 0.001).astype(int))
            outside = hits_after == 0
        ang = np.degrees(np.arctan2(out[:, 0], -out[:, 1]))     # 0 = front (-Y), +-180 = back
        print(tag, "neck skin points in the collar band:", len(P), " outside every cloth layer:", outside.sum())
        for lo in range(-180, 180, 45):
            m = (ang >= lo) & (ang < lo + 45)
            print("   angle %4d..%4d: %4d of %4d outside" % (lo, lo + 45, (outside & m).sum(), m.sum()))
