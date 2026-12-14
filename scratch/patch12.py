p = "garmentfit/core/cleanup.py"; s = open(p, encoding="utf-8").read()
a = '''        j0 = body.rest[bix["foot_" + side]][:3, 3]; j1 = body.rest[bix["ball_" + side]][:3, 3]'''
b = '''        # the shoe sits on the foot: its sole goes down (or up) to the foot's sole; the trouser leg above stretches from the knee
        sole_b = body.verts[bsel][:, 2].min(); sole_g = G[gsel][:, 2].min(); dz = sole_b - sole_g
        if abs(dz) > 0.003 and "calf_" + side in bix:
            zk = body.rest[bix["calf_" + side]][2, 3]; za = body.rest[bix["foot_" + side]][2, 3]
            sgn = np.sign(body.rest[bix["foot_" + side]][0, 3] - body.rest[bix["pelvis"]][0, 3]) if "pelvis" in bix else 1.0
            px = body.rest[bix["pelvis"]][0, 3] if "pelvis" in bix else 0.0
            onside = sgn * (G[:, 0] - px) > 0.01
            w = np.clip((zk - G[:, 2]) / max(zk - za, 1e-3), 0, 1) * onside
            G[:, 2] += w * dz
            done.append("%s: shoe moved %+.1f cm onto the foot" % (side, 100 * dz))
        j0 = body.rest[bix["foot_" + side]][:3, 3]; j1 = body.rest[bix["ball_" + side]][:3, 3]'''
assert a in s; s = s.replace(a, b)
a = '''def drop_stretched(G, G_shape, F, keep, limit=4.0):
    """Triangles stretched over `limit` against the garment's own shape that survived the fit (sleeve cloth is exempt there)."""
    r = (np.linalg.norm(G[F] - G[F][:, [1, 2, 0]], axis=2) / (np.linalg.norm(G_shape[F] - G_shape[F][:, [1, 2, 0]], axis=2) + 1e-9)).max(1)
    return keep & ~(r > limit)'''
b = '''def drop_stretched(G, G_shape, F, keep, limit=4.0, min_len=0.04):
    """Webs: triangles stretched over `limit` against the garment's own shape AND longer than `min_len` (a small stretched
    triangle is harmless; deleting it leaves a visible hole, as on the Dapper Don jacket hem)."""
    L1 = np.linalg.norm(G[F] - G[F][:, [1, 2, 0]], axis=2)
    r = (L1 / (np.linalg.norm(G_shape[F] - G_shape[F][:, [1, 2, 0]], axis=2) + 1e-9)).max(1)
    return keep & ~((r > limit) & (L1.max(1) > min_len))'''
assert a in s; s = s.replace(a, b); open(p, "w", encoding="utf-8").write(s)
p = "garmentfit/core/qa.py"; s = open(p, encoding="utf-8").read()
a = '''    sl = int(((tri_e.max(1) > 0.30) | ((tri_e / (tri0 + 1e-9)).max(1) > 4.0)).sum())
    gate("G6", "Slivers (edge > 30 cm or > 4x stretch)", sl, "0", "triangles", sl == 0)'''
b = '''    sl = int(((tri_e.max(1) > 0.30) | (((tri_e / (tri0 + 1e-9)).max(1) > 4.0) & (tri_e.max(1) > 0.04))).sum())
    gate("G6", "Slivers (edge > 30 cm, or > 4x stretched and > 4 cm)", sl, "0", "triangles", sl == 0)'''
assert a in s; s = s.replace(a, b); open(p, "w", encoding="utf-8").write(s); print("ok")
