"""Mesh clean-up after the fit."""
from __future__ import annotations

import numpy as np

SKIN_BONES = ("head", "hand", "thumb", "index", "middle", "ring", "pinky", "metacarpal", "wrist")
FOOT_BONES = ("foot", "ball", "toe")


def long_edges(G, F, limit=0.30):
    """Triangles with an edge longer than `limit` metres (the migrated Ismail shirt had 1.5 m slivers that drew a line in the air).
    Not lower: the simplified mesh has real 10-14 cm triangles on flat cloth (the back of trouser legs)."""
    L = np.linalg.norm(G[F] - G[F][:, [1, 2, 0]], axis=2).max(1)
    return L > limit


def bone_dominance(F, w_idx, w_val, bones, keys):
    hit = np.array([any(k in b for k in keys) for b in bones])
    w = (w_val * hit[np.maximum(w_idx, 0)] * (w_idx >= 0)).sum(1)
    return w[F].mean(1)


def remove_character_skin(G, F, w_idx, w_val, bones, uv=None, texture=None, log=print):
    """For full characters (Meshy 'biped' downloads): drop the head and hands (triangles skinned mostly to them).
    Necks and collars stay: neck_01/02 aren't skin bones here."""
    d = bone_dominance(F, w_idx, w_val, bones, SKIN_BONES)
    drop = d > 0.6
    log("full character: %d head/hand triangles removed" % int(drop.sum()))
    return drop


def tidy(F, keep):
    """indices of unused vertices after dropping triangles (for stats)."""
    used = np.zeros(F.max() + 1, bool); used[F[keep].ravel()] = True
    return used


def final_collide(G, body, margin=0.004, keep_mask=None, iters=6, log=print):
    """Last smooth push of any garment point still inside the body (after the collar step, which can move cloth into the
    shoulders). Same method as the fit's collision pass: per-point needs blended over 2-3 cm, so layers move together."""
    from scipy.spatial import cKDTree
    from garmentfit.core.qa import mesh_normals
    BN = mesh_normals(body.verts, body.faces)
    tree = cKDTree(body.verts)
    G = G.copy(); moved = 0
    for it in range(iters):
        dd, jj = tree.query(G); sd = np.sum((G - body.verts[jj]) * BN[jj], 1)
        need = np.where((dd < 0.06) & (sd < margin * 0.5), margin * 0.5 - sd, 0.0)
        if keep_mask is not None:
            need[~keep_mask] = 0
        hot = np.where(need > 0)[0]
        if len(hot) == 0:
            break
        Rr = 0.025 if it < 3 else 0.012
        dvec = BN[jj[hot]] * need[hot, None]
        lists = cKDTree(G[hot]).query_ball_point(G, Rr * 1.5)
        disp = np.zeros_like(G)
        for i, l in enumerate(lists):
            if not l:
                continue
            l = np.array(l); dl = np.linalg.norm(G[hot[l]] - G[i], axis=1); w = np.exp(-(dl / Rr) ** 2)
            disp[i] = (w[:, None] * dvec[l]).sum(0) / w.sum() * np.exp(-(dl.min() / Rr) ** 2) * 1.2
        G += disp; moved = max(moved, len(hot))
    if moved:
        log("final collision: up to %d points pushed out of the body" % moved)
    return G


def body_poke_push(G, F, keep, body, margin=0.004, z_span=None, iters=4, log=print):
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
        # fast pre-check: a skin point covered by cloth along its normal is fine; only misses can be poking through
        hit = tm.ray.intersects_any(body.verts[cand] + BN[cand] * 0.0005, BN[cand])
        cand = cand[~hit]
        if len(cand) == 0:
            break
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


def drop_stretched(G, G_shape, F, keep, limit=4.0, min_len=0.04):
    """Webs: triangles stretched over `limit` against the garment's own shape AND longer than `min_len` (a small stretched
    triangle is harmless; deleting it leaves a visible hole, as on the Dapper Don jacket hem)."""
    L1 = np.linalg.norm(G[F] - G[F][:, [1, 2, 0]], axis=2)
    r = (L1 / (np.linalg.norm(G_shape[F] - G_shape[F][:, [1, 2, 0]], axis=2) + 1e-9)).max(1)
    return keep & ~((r > limit) & (L1.max(1) > min_len))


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
        # the shoe sits on the foot: its sole goes down (or up) to the foot's sole; the trouser leg above stretches from the knee
        sole_b = body.verts[bsel][:, 2].min(); sole_g = G[gsel][:, 2].min(); dz = sole_b - sole_g
        if abs(dz) > 0.003 and "calf_" + side in bix:
            zk = body.rest[bix["calf_" + side]][2, 3]; za = body.rest[bix["foot_" + side]][2, 3]
            sgn = np.sign(body.rest[bix["foot_" + side]][0, 3] - body.rest[bix["pelvis"]][0, 3]) if "pelvis" in bix else 1.0
            px = body.rest[bix["pelvis"]][0, 3] if "pelvis" in bix else 0.0
            onside = sgn * (G[:, 0] - px) > 0.01
            w = np.clip((zk - G[:, 2]) / max(zk - za, 1e-3), 0, 1) * onside
            G[:, 2] += w * dz
            done.append("%s: shoe moved %+.1f cm onto the foot" % (side, 100 * dz))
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


def cover_feet(G, F, keep, w_idx, w_val, body, log=print, iters=5):
    """Foot skin points with no shoe over them (toes poking through a thin toe box): nearby shoe cloth is pushed out along the
    foot's surface normal until it covers the point with 3 mm to spare. Pushes are blended over 2.5 cm so the shoe stays smooth."""
    import trimesh
    from scipy.spatial import cKDTree
    from garmentfit.core.qa import mesh_normals
    bix = {n: i for i, n in enumerate(body.bones)}
    fb = [bix[n] for n in ("foot_l", "ball_l", "foot_r", "ball_r") if n in bix]
    if not fb:
        return G
    BN = mesh_normals(body.verts, body.faces)
    foot = np.where((np.isin(body.w_idx, fb) * body.w_val).sum(1) > 0.5)[0]
    shoe = (np.isin(w_idx, fb) * w_val).sum(1) > 0.3
    used = np.zeros(len(G), bool); used[F[keep].ravel()] = True
    shoe &= used
    if shoe.sum() < 30 or len(foot) < 30:
        return G
    G = G.copy(); total = 0
    for it in range(iters):
        tm = trimesh.Trimesh(G, F[keep], process=False)
        org = body.verts[foot] + BN[foot] * 5e-4
        hit = tm.ray.intersects_any(org, BN[foot])
        bad = foot[~hit]
        if len(bad) == 0:
            break
        total = max(total, len(bad))
        # where the shoe surface is along the normal is unknown (no hit): push nearby shoe points out past the skin point
        si = np.where(shoe)[0]
        tree = cKDTree(G[si])
        disp = np.zeros_like(G); wsum = np.zeros(len(G))
        for b in bad:
            p = body.verts[b]; n = BN[b]
            for j in tree.query_ball_point(p, 0.025):
                v = si[j]
                need = (p @ n + 0.003) - (G[v] @ n)
                if need > 0:
                    w = np.exp(-(np.linalg.norm(G[v] - p) / 0.012) ** 2)
                    disp[v] += w * need * n; wsum[v] += w
        m = wsum > 0
        G[m] += disp[m] / wsum[m][:, None]
    if total:
        log("shoes: toe box raised over %d foot points that poked through" % total)
    return G
