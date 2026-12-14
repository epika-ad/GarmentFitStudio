import re
p = "garmentfit/core/cleanup.py"; s = open(p, encoding="utf-8").read()
s = s.replace('''def long_edges(G, F, limit=0.12):
    """Triangles with an edge longer than `limit` metres (the migrated Ismail shirt had 1.5 m slivers that drew a line in the air)."""''',
'''def long_edges(G, F, limit=0.30):
    """Triangles with an edge longer than `limit` metres (the migrated Ismail shirt had 1.5 m slivers that drew a line in the air).
    Not lower: the simplified mesh has real 10-14 cm triangles on flat cloth (the back of trouser legs)."""''')
s += '''

def fit_shoes(G, F, w_idx, w_val, body, keep, log=print):
    """Garment shoes shorter than the body's feet leave toes sticking out: stretch each shoe along the foot until it
    reaches past the toes (+8 mm), and widen it to the foot's width (+4 mm each side)."""
    bix = {n: i for i, n in enumerate(body.bones)}
    G = G.copy(); done = []
    for side in "lr":
        fb = [bix[n] for n in ("foot_" + side, "ball_" + side) if n in bix]
        if len(fb) < 2:
            continue
        fdom = np.isin(w_idx, fb) * w_val
        gsel = (fdom.sum(1) > 0.5)
        used = np.zeros(len(G), bool); used[F[keep].ravel()] = True
        gsel &= used
        bsel = (np.isin(body.w_idx, fb) * body.w_val).sum(1) > 0.5
        if gsel.sum() < 30 or bsel.sum() < 30:
            continue
        j0 = body.rest[bix["foot_" + side]][:3, 3]; j1 = body.rest[bix["ball_" + side]][:3, 3]
        ax = j1 - j0; ax[2] = 0; ax /= np.linalg.norm(ax)
        side_ax = np.cross([0, 0, 1.0], ax)
        tb = (body.verts[bsel] - j0) @ ax; tg = (G[gsel] - j0) @ ax
        reach_b, reach_g = tb.max(), tg.max()
        if reach_g < reach_b + 0.008:
            k = (reach_b + 0.008) / max(reach_g, 1e-3)
            t = (G[gsel] - j0) @ ax
            G[gsel] += np.outer(np.clip(t, 0, None) * (k - 1), ax)
        wb = np.ptp((body.verts[bsel] - j0) @ side_ax); wg = np.ptp((G[gsel] - j0) @ side_ax)
        if wg < wb + 0.008:
            c = np.median((G[gsel] - j0) @ side_ax); u = (G[gsel] - j0) @ side_ax - c
            G[gsel] += np.outer(u * ((wb + 0.008) / max(wg, 1e-3) - 1), side_ax)
        done.append("%s: toe reach %.1f -> %.1f cm (foot %.1f)" % (side, 100 * reach_g, 100 * ((G[gsel] - j0) @ ax).max(), 100 * reach_b))
    if done:
        log("shoes: " + "; ".join(done))
    return G
'''
open(p, "w", encoding="utf-8").write(s)
p = "garmentfit/core/qa.py"; s = open(p, encoding="utf-8").read()
s = s.replace('''    sl = int(((tri_e.max(1) > 0.12) | ((tri_e / (tri0 + 1e-9)).max(1) > 4.0)).sum())
    gate("G6", "Slivers (edge > 12 cm or > 4x stretch)", sl, "0", "triangles", sl == 0)''', '''    sl = int(((tri_e.max(1) > 0.30) | ((tri_e / (tri0 + 1e-9)).max(1) > 4.0)).sum())
    gate("G6", "Slivers (edge > 30 cm or > 4x stretch)", sl, "0", "triangles", sl == 0)''')
s = s.replace("G6  slivers                           triangles with an edge > 12 cm or > 4x stretch         0", "G6  slivers                           triangles with an edge > 30 cm or > 4x stretch         0")
# coverage: torso + legs (+ arms when the garment has sleeves)
s = s.replace('''def coverage(body, G, F, cover_span, garment_has_sleeves):
    """share of torso skin points (in the covered height span) with no garment over them along the skin normal."""
    import trimesh
    z0, z1 = cover_span
    dom = np.array([body.bones[i] for i in body.w_idx[:, 0]])
    torso = np.array([d.startswith(("spine", "pelvis", "clavicle")) for d in dom])
    BN = mesh_normals(body.verts, body.faces)
    m = torso & (body.verts[:, 2] > z0 + 0.03) & (body.verts[:, 2] < z1 - 0.03)
    idx = np.where(m)[0]
    if len(idx) == 0:
        return 0.0, 0
    tm = trimesh.Trimesh(G, F, process=False)
    hit = tm.ray.intersects_any(body.verts[idx] + BN[idx] * 0.0005, BN[idx])
    miss = (~hit).sum()
    return 100.0 * miss / len(idx), int(miss)''', '''def coverage(body, G, F, cover_span, garment_has_sleeves, parts=("torso",)):
    """share of skin points of the given parts (in the covered height span) with no garment over them along the skin normal.
    parts: torso | legs | arms."""
    import trimesh
    z0, z1 = cover_span
    dom = np.array([body.bones[i] for i in body.w_idx[:, 0]])
    keys = {"torso": ("spine", "pelvis", "clavicle"), "legs": ("thigh", "calf"), "arms": ("upperarm", "lowerarm")}
    sel = np.zeros(len(dom), bool)
    for p_ in parts:
        sel |= np.array([d.startswith(keys[p_]) for d in dom])
    BN = mesh_normals(body.verts, body.faces)
    m = sel & (body.verts[:, 2] > z0 + 0.03) & (body.verts[:, 2] < z1 - 0.03)
    if "arms" in parts:  # the lower forearm near the cuff is often bare by design
        bix = {n: i for i, n in enumerate(body.bones)}
        for sd_ in "lr":
            if "hand_" + sd_ in bix:
                m &= np.linalg.norm(body.verts - body.rest[bix["hand_" + sd_]][:3, 3], axis=1) > 0.10
    idx = np.where(m)[0]
    if len(idx) == 0:
        return 0.0, 0
    tm = trimesh.Trimesh(G, F, process=False)
    hit = tm.ray.intersects_any(body.verts[idx] + BN[idx] * 0.0005, BN[idx])
    miss = (~hit).sum()
    return 100.0 * miss / len(idx), int(miss)''')
s = s.replace('''    cov, miss = coverage(body, G, F, cover_span, sleeves)
    gate("G4", "Torso skin left uncovered", cov, "< 0.2", "% of torso points", cov < 0.2)''', '''    cov, miss = coverage(body, G, F, cover_span, sleeves, ("torso",))
    gate("G4", "Torso skin left uncovered", cov, "< 0.2", "% of torso points", cov < 0.2)
    if legs:
        cov, miss = coverage(body, G, F, cover_span, sleeves, ("legs",))
        gate("G4", "Leg skin left uncovered", cov, "< 0.2", "% of leg points", cov < 0.2)
    if sleeves:
        cov, miss = coverage(body, G, F, cover_span, sleeves, ("arms",))
        gate("G4", "Arm skin left uncovered (sleeves)", cov, "< 0.5", "% of arm points", cov < 0.5)''')
s = s.replace("def run_gates(body, G, F, WI, WV, G_shape, cover_span, skin_neck=None, export_check=None, seconds=None, sleeves=True):",
              "def run_gates(body, G, F, WI, WV, G_shape, cover_span, skin_neck=None, export_check=None, seconds=None, sleeves=True, legs=False):")
open(p, "w", encoding="utf-8").write(s)
p = "garmentfit/pipeline.py"; s = open(p, encoding="utf-8").read()
a = '''            gates = qa.run_gates(body, GR, Fk, TI, TW, r["garm_aligned"], span, skin_neck=skin, sleeves=det["sleeves"])'''
assert a in s
s = s.replace(a, '''            gates = qa.run_gates(body, GR, Fk, TI, TW, r["garm_aligned"], span, skin_neck=skin, sleeves=det["sleeves"], legs=det["legs"])''')
a = '''            used_v = np.zeros(len(GR), bool); used_v[F[keep].ravel()] = True'''
assert a in s
s = s.replace(a, '''            if opt.keep_garment_shoes and det["shoes"]:
                GR = cleanup.fit_shoes(GR, F, TI, TW, body, keep, log=say)
            used_v = np.zeros(len(GR), bool); used_v[F[keep].ravel()] = True''')
open(p, "w", encoding="utf-8").write(s); print("ok")
