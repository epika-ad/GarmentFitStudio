"""Character Creator outfit -> MetaHuman (or any UE-skeleton body), without reshaping the clothes.

1) bone-by-bone map: every CC bone is rotated, moved and scaled along its length onto the matching body bone; the CC skin and
   outfit follow with the CC skin weights (linear blend of the per-bone maps);
2) residual: each cloth point keeps its exact offset from the mapped CC skin and sits at the same spot on the new body
   (skipped in bone-only mode, where the outfit keeps its own shape and only follows the bones);
3) weights from the new body at that spot. Writes an FBX on the body's skeleton.

Recipe that matched the CC originals exactly (Luigj, Isa, 10 Nov 2026): body proportions set from the CC joints, then
bone_only + torso_rigid + poke_push + collide with the face mesh's neck.
"""
from __future__ import annotations

import os

import numpy as np

SKIN_WORDS = ("skin", "nail", "body", "head")
NEVER_CLOTH = ("eye", "cornea", "teeth", "tongue", "tearline", "occlusion", "eyelash", "lash", "brow", "scalp", "beard", "moustache",
               "mustache", "hair", "invisible", "tear")


def guess_materials(names):
    """(skin, cloth) slot names of a Character Creator export."""
    skin = [n for n in names if n.lower().startswith("std_skin") or n.lower().startswith("std_nails") or
            (any(w in n.lower() for w in ("skin", "nail")) and not any(w in n.lower() for w in NEVER_CLOTH))]
    cloth = [n for n in names if n not in skin and not any(w in n.lower() for w in NEVER_CLOTH) and not n.lower().startswith("std_")]
    return skin, cloth


def pairs(torso_rigid=False):
    """(cc bone, cc child, body bone, body child)"""
    P = [("CC_Base_Pelvis", "CC_Base_Waist", "pelvis", "spine_01"), ("CC_Base_Waist", "CC_Base_Spine01", "spine_01", "spine_03"),
         ("CC_Base_Spine01", "CC_Base_Spine02", "spine_03", "spine_05"), ("CC_Base_Spine02", "CC_Base_NeckTwist01", "spine_05", "neck_01"),
         ("CC_Base_NeckTwist01", "CC_Base_Head", "neck_01", "head")]
    if torso_rigid:                  # whole torso as one piece (pelvis..head), so tops and trousers stay joined
        P = [("CC_Base_Pelvis", "CC_Base_Head", "pelvis", "head")]
    for s, S in (("l", "L"), ("r", "R")):
        P += [("CC_Base_%s_Clavicle" % S, "CC_Base_%s_Upperarm" % S, "clavicle_" + s, "upperarm_" + s),
              ("CC_Base_%s_Upperarm" % S, "CC_Base_%s_Forearm" % S, "upperarm_" + s, "lowerarm_" + s),
              ("CC_Base_%s_Forearm" % S, "CC_Base_%s_Hand" % S, "lowerarm_" + s, "hand_" + s),
              ("CC_Base_%s_Hand" % S, "CC_Base_%s_Mid1" % S, "hand_" + s, "middle_01_" + s),
              ("CC_Base_%s_Thigh" % S, "CC_Base_%s_Calf" % S, "thigh_" + s, "calf_" + s),
              ("CC_Base_%s_Calf" % S, "CC_Base_%s_Foot" % S, "calf_" + s, "foot_" + s),
              ("CC_Base_%s_Foot" % S, "CC_Base_%s_ToeBase" % S, "foot_" + s, "ball_" + s)]
    return P


def rot_between(a, b):
    from scipy.spatial.transform import Rotation as Rot
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    return Rot.from_rotvec(v / np.linalg.norm(v) * np.arccos(np.clip(c, -1, 1))).as_matrix()


def bone_maps(cc, mh, torso_rigid=False, neck_rigid=False):
    cb = {n: i for i, n in enumerate(cc.bones)}; mb = {n: i for i, n in enumerate(mh.bones)}
    P = lambda b, i: b.rest[i][:3, 3]
    maps = {}
    for a, ac, m, mc in pairs(torso_rigid):
        if a not in cb or ac not in cb or m not in mb or mc not in mb:
            continue
        dc = P(cc, cb[ac]) - P(cc, cb[a]); dm = P(mh, mb[mc]) - P(mh, mb[m])
        R = rot_between(dc, dm); s = float(np.clip(np.linalg.norm(dm) / max(np.linalg.norm(dc), 1e-6), 0.75, 1.3))
        if neck_rigid and a in ("CC_Base_NeckTwist01", "CC_Base_Spine02"):
            s = 1.0  # collars and neckbands keep their size: never stretch them along a longer neck
        # scale along the bone only; across the bone keep the CC size (cloth thickness and body girth stay his)
        u = dc / np.linalg.norm(dc); Sm = np.eye(3) + (s - 1) * np.outer(u, u)
        A = R @ Sm; maps[cb[a]] = (A, P(cc, cb[a]), P(mh, mb[m]))
    if "CC_Base_Pelvis" not in cb or cb["CC_Base_Pelvis"] not in maps:
        raise ValueError("The source is not a Character Creator rig (CC_Base_Pelvis ... not found), or the body has no UE bone names (pelvis, spine_01 ...).")
    full = {}
    for i in range(len(cc.bones)):           # every other CC bone uses its nearest mapped ancestor
        j = i
        while j >= 0 and j not in maps:
            j = cc.parents[j]
        full[i] = maps.get(j, maps[cb["CC_Base_Pelvis"]])
    return full


def outward(N, V, body, faces):
    """flip the whole normal set if most normals point toward their own bone instead of away (works in any pose)"""
    vs = np.unique(faces); jpos = body.rest[body.w_idx[vs, 0]][:, :3, 3]
    share = np.mean(np.sum(N[vs] * (V[vs] - jpos), 1) > 0)
    return (N if share >= 0.5 else -N), share


def apply_maps(V, WI, WV, full):
    out = np.zeros_like(V)
    for k in range(WI.shape[1]):
        idx = WI[:, k]; w = WV[:, k]
        ok = (idx >= 0) & (w > 0)
        for b in np.unique(idx[ok]):
            sel = ok & (idx == b); A, c0, c1 = full[int(b)]
            out[sel] += w[sel, None] * ((V[sel] - c0) @ A.T + c1)
    sw = np.clip((WV * (WI >= 0)).sum(1), 1e-6, None)
    return out / sw[:, None]


def with_face_neck(mh, face_path, log=print):
    """Collision body: the body plus the face mesh's neck (a MetaHuman's neck skin is in the face mesh)."""
    import dataclasses
    from scipy.spatial import cKDTree
    from garmentfit.io import worker
    fa = worker.call("load_body", face_path); zcut = mh.rest[mh.bones.index("neck_01")][2, 3] + 0.07
    keepf = (fa.verts[fa.faces][:, :, 2] < zcut).all(1); fv = np.unique(fa.faces[keepf]); rmf = -np.ones(len(fa.verts), int); rmf[fv] = np.arange(len(fv)) + len(mh.verts)
    _, nj = cKDTree(mh.verts).query(fa.verts[fv])
    log("collision body + face neck: %d face triangles below %.1f cm" % (keepf.sum(), 100 * zcut))
    return dataclasses.replace(mh, verts=np.vstack([mh.verts, fa.verts[fv]]), faces=np.vstack([mh.faces, rmf[fa.faces[keepf]]]),
                               w_idx=np.vstack([mh.w_idx, mh.w_idx[nj]]), w_val=np.vstack([mh.w_val, mh.w_val[nj]]))


def transfer(cc_path, body_path, out_path, skin_mats, cloth_mats, extra_mm=0.0, bone_only=False, torso_rigid=False, neck_rigid=False,
             no_collide=False, collide_face=None, poke_push=False, arm_tubes=False, seam_weld_cm=0.0, cc_joint_fix=None, layers=None,
             log=print, progress=None, cc=None, mh=None):
    """Returns dict with the written path, the mapped CC skin, and stats. cc / mh: already loaded bodies (optional)."""
    import trimesh
    from scipy.spatial import cKDTree
    from garmentfit.core import qa
    from garmentfit.core.cleanup import final_collide
    from garmentfit.io import worker
    from garmentfit.io.fbx_write import write_skinned_garment
    step = progress or (lambda f, m: None)
    extra = float(extra_mm or 0) / 1000
    step(0.02, "Reading the Character Creator file")
    cc = cc or worker.call("load_body", cc_path)
    step(0.10, "Reading the body")
    mh = mh or worker.call("load_body", body_path)
    stats = {}
    if cc_joint_fix:                     # CC rigs that do not sit in their mesh (Isa: elbows 10 cm off): these joints from the skin weights
        from garmentfit.core.ccjoints import estimate, JOINTS
        est = estimate(cc)
        names = list(JOINTS) if cc_joint_fix in (True, "all", "*") else [j.strip() for j in str(cc_joint_fix).split(",") if j.strip()]
        moved = {}
        for j in names:
            if j in est and j in cc.bones:
                i = cc.bones.index(j); d = 100 * np.linalg.norm(cc.rest[i][:3, 3] - est[j]); moved[j] = round(float(d), 1)
                log("joint %s moved %.1f cm to the mesh" % (j, d)); cc.rest[i][:3, 3] = est[j]
        stats["joints_moved_cm"] = moved
    step(0.18, "Mapping bone by bone")
    full = bone_maps(cc, mh, torso_rigid, neck_rigid)
    mapped = apply_maps(cc.verts, cc.w_idx, cc.w_val, full)
    skin_t = np.isin(cc.mat, [cc.material_names.index(n) for n in skin_mats if n in cc.material_names])
    cloth_t = np.isin(cc.mat, [cc.material_names.index(n) for n in cloth_mats if n in cc.material_names])
    if not cloth_t.any():
        raise ValueError("None of the cloth materials %s are in %s (it has %s)." % (cloth_mats, os.path.basename(cc_path), cc.material_names))
    if not skin_t.any():
        raise ValueError("None of the skin materials %s are in %s (it has %s)." % (skin_mats, os.path.basename(cc_path), cc.material_names))
    sk_v = np.unique(cc.faces[skin_t]); d, _ = cKDTree(mh.verts).query(mapped[sk_v])
    log("mapped CC skin vs body: median %.1f mm, 90%% %.1f mm, max %.1f mm" % (1000 * np.median(d), 1000 * np.percentile(d, 90), 1000 * d.max()))
    stats["skin_match_mm"] = dict(median=round(1000 * float(np.median(d)), 1), p90=round(1000 * float(np.percentile(d, 90)), 1))
    step(0.30, "Placing the cloth on the new body")
    tmS = trimesh.Trimesh(mapped, cc.faces[skin_t], process=False); tmM = trimesh.Trimesh(mh.verts, mh.faces, process=False)
    used = np.unique(cc.faces[cloth_t]); C = mapped[used]
    cp, dist, tid = trimesh.proximity.closest_point(tmS, C)
    NS, sh1 = outward(qa.mesh_normals(mapped, cc.faces[skin_t]), mapped, cc, cc.faces[skin_t]); trS = cc.faces[skin_t][tid]
    bS = trimesh.triangles.points_to_barycentric(mapped[trS], cp)
    nS = (NS[trS] * bS[..., None]).sum(1); nS /= np.linalg.norm(nS, axis=1, keepdims=True) + 1e-12
    off = C - cp; dn = (off * nS).sum(1); dt = off - dn[:, None] * nS
    log("cloth offset from skin: median %.1f mm, negative share %.3f (CC normals outward %.2f)" % (1000 * np.median(dn), np.mean(dn < 0), sh1))
    dn = np.maximum(dn, 0.001)                       # cloth is never inside the skin
    mpnt, mdist, mtid = trimesh.proximity.closest_point(tmM, cp)
    NM, sh2 = outward(qa.mesh_normals(mh.verts, mh.faces), mh.verts, mh, mh.faces); trM = mh.faces[mtid]; log("body normals outward %.2f" % sh2)
    bM = trimesh.triangles.points_to_barycentric(mh.verts[trM], mpnt)
    nM = (NM[trM] * bM[..., None]).sum(1); nM /= np.linalg.norm(nM, axis=1, keepdims=True) + 1e-12
    newC = mpnt + nM * (dn + extra)[:, None] + dt
    if bone_only:                                    # outfit is the outer surface itself: keep its shape, only follow the bones
        newC = C.copy(); log("bone-only transfer: outfit shape kept as is")
    log("cloth points %d: skin spot moved median %.1f mm, 90%% %.1f mm, max %.1f mm" % (len(C), 1000 * np.median(mdist), 1000 * np.percentile(mdist, 90), 1000 * mdist.max()))
    step(0.40, "Skin weights from the body")
    WIo = -np.ones((len(C), 6), np.int32); WVo = np.zeros((len(C), 6), np.float32)
    for k in range(len(C)):
        acc = {}
        for c in range(3):
            v = trM[k, c]
            for j in range(mh.w_idx.shape[1]):
                if mh.w_idx[v, j] >= 0 and mh.w_val[v, j] > 0:
                    acc[mh.w_idx[v, j]] = acc.get(mh.w_idx[v, j], 0) + bM[k, c] * mh.w_val[v, j]
        top = sorted(acc.items(), key=lambda x: -x[1])[:6]; s = sum(w for _, w in top) or 1
        for j, (bi, w) in enumerate(top):
            WIo[k, j] = bi; WVo[k, j] = w / s
    order = [x for x in (layers or []) if x]
    if order:                            # layering: inner layers never come out through outer layers (inner..outer material names)
        step(0.50, "Layering")
        rm0 = -np.ones(len(cc.verts), int); rm0[used] = np.arange(len(used))
        FF = rm0[cc.faces[cloth_t]]; MM = np.array([cc.material_names[m] for m in cc.mat[cloth_t]])
        btree = cKDTree(mh.verts)
        for oi in range(len(order) - 1, 0, -1):
            outer = FF[MM == order[oi]]
            if len(outer) == 0:
                continue
            tmO = trimesh.Trimesh(newC, outer, process=False)
            for ii in range(oi):
                inner_v = np.unique(FF[MM == order[ii]])
                if len(inner_v) == 0:
                    continue
                # only where the outer layer really covers the point: a ray from the point toward the body must hit the outer layer
                _, bjj = btree.query(newC[inner_v]); inward = mh.verts[bjj] - newC[inner_v]
                ln = np.linalg.norm(inward, axis=1, keepdims=True); inward = inward / np.maximum(ln, 1e-9)
                hit = np.zeros(len(inner_v), bool); depth = np.zeros(len(inner_v))
                locs, ri, _ = tmO.ray.intersects_location(newC[inner_v], inward, multiple_hits=False)
                if len(ri):
                    dd_ = np.linalg.norm(locs - newC[inner_v][ri], axis=1); ok_ = dd_ < 0.03
                    hit[ri[ok_]] = True; depth[ri[ok_]] = dd_[ok_]
                newC[inner_v[hit]] += inward[hit] * (depth[hit] + 0.003)[:, None]
                log("layer %s under %s: %d points pulled in" % (order[ii], order[oi], int(hit.sum())))
    pin0 = qa.poke(mh, newC, WIo, WVo, {})
    mhc = with_face_neck(mh, collide_face, log) if collide_face else mh
    if not no_collide:                   # no collision pushes at all: diagnostics, or bodies that fit inside the clothes
        step(0.58, "Pushing cloth out of the body")
        newC = final_collide(newC, mhc, margin=0.003, iters=6, log=lambda *a: None)
    if arm_tubes:                        # widen each sleeve slice evenly around the arm bone where the arm is thicker
        step(0.64, "Sleeves")
        mb = {n: i for i, n in enumerate(mh.bones)}; MV = mh.verts; mdom = np.array([mh.bones[i] for i in mh.w_idx[:, 0]])
        for side in "lr":
            for a, b in (("upperarm_" + side, "lowerarm_" + side), ("lowerarm_" + side, "hand_" + side)):
                p0 = mh.rest[mb[a]][:3, 3]; p1 = mh.rest[mb[b]][:3, 3]; ax = p1 - p0; L = np.linalg.norm(ax); ax = ax / L

                def tr(P):
                    t = (P - p0) @ ax / L; rad = (P - p0) - np.outer(t * L, ax); return t, rad, np.linalg.norm(rad, axis=1)
                pre = a.split("_")[0]; sv = np.array([dd.startswith(pre) and dd.endswith("_" + side) for dd in mdom]); ts, _, rs = tr(MV[sv])
                S_ = side.upper(); seg = "Upperarm" if a.startswith("upperarm") else "Forearm"
                ccdom = np.array([cc.bones[i] for i in cc.w_idx[used, 0]])
                onarm = np.array([dd.startswith("CC_Base_%s_%s" % (S_, seg)) or (seg == "Forearm" and dd.startswith("CC_Base_%s_Elbow" % S_)) for dd in ccdom])
                tc, radc, rc = tr(newC); cand = (tc > 0.0) & (tc < 1.0) & onarm
                if cand.sum() < 30:
                    continue
                _, rads, _ = tr(MV[sv]); bins = np.linspace(0.05, 0.95, 10); mids = 0.5 * (bins[1:] + bins[:-1])
                sh = np.zeros((len(bins) - 1, 3))
                for j in range(len(bins) - 1):
                    ms = (ts >= bins[j]) & (ts < bins[j + 1]); mc = cand & (tc >= bins[j]) & (tc < bins[j + 1])
                    if ms.sum() > 5 and mc.sum() > 5:
                        sh[j] = rads[ms].mean(0) - radc[mc].mean(0)
                shp = np.stack([np.interp(tc[cand], mids, sh[:, k]) for k in range(3)], 1)
                newC[cand] += shp; tc, radc, rc = tr(newC)
                log("sleeve %s: centred, shift up to %.1f mm" % (a, 1000 * np.linalg.norm(sh, axis=1).max()))
                kk = np.ones(len(bins) - 1)
                for j in range(len(bins) - 1):
                    ms = (ts >= bins[j]) & (ts < bins[j + 1]); mc = cand & (tc >= bins[j]) & (tc < bins[j + 1])
                    if ms.sum() > 5 and mc.sum() > 5:
                        kk[j] = max(1.0, (np.percentile(rs[ms], 98) + 0.008) / max(np.percentile(rc[mc], 5), 1e-3))
                kk = np.convolve(np.r_[kk[0], kk, kk[-1]], [0.25, 0.5, 0.25], mode="valid")
                f = np.interp(tc[cand], 0.5 * (bins[1:] + bins[:-1]), kk)
                newC[cand] = p0 + np.outer(tc[cand] * L, ax) + radc[cand] * f[:, None]
                log("sleeve %s: widened up to x%.2f" % (a, kk.max()))
    if poke_push:
        step(0.70, "Pushing out body parts that poke through")
        from garmentfit.core.cleanup import body_poke_push
        rm1 = -np.ones(len(cc.verts), int); rm1[used] = np.arange(len(used)); F1 = rm1[cc.faces[cloth_t]]
        for _ in range(3):
            newC = body_poke_push(newC, F1, np.ones(len(F1), bool), mhc, margin=0.004, log=log)
        newC = final_collide(newC, mhc, margin=0.003, iters=4, log=lambda *a: None)
    if seam_weld_cm and float(seam_weld_cm) > 0:     # close seam gaps between separate cloth pieces (open edges facing another piece)
        import scipy.sparse as sp_
        from scipy.sparse.csgraph import connected_components
        rmw = -np.ones(len(cc.verts), int); rmw[used] = np.arange(len(used)); Fw = rmw[cc.faces[cloth_t]]
        E = np.sort(np.vstack([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1); ue, cnt = np.unique(E, axis=0, return_counts=True); bv = np.unique(ue[cnt == 1])
        A = sp_.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(newC), len(newC))); _, lab = connected_components(A, directed=False)
        tb = cKDTree(newC[bv]); lim = float(seam_weld_cm) / 100; mid = newC.copy(); hits = 0
        for k, v in enumerate(bv):
            for j in tb.query_ball_point(newC[v], lim):
                u = bv[j]
                if lab[u] != lab[v]:
                    mid[v] = 0.5 * (newC[v] + newC[u]); hits += 1; break
        newC = mid; log("seam weld: %d open-edge points pulled to the facing piece" % hits)
    pin = qa.poke(mh, newC, WIo, WVo, {})
    log("cloth points inside the body at rest: %d -> %d after the pushes" % (pin0, pin))
    stats["inside_rest_before"] = int(pin0); stats["inside_rest_after"] = int(pin)
    step(0.80, "Writing the FBX")
    rm = -np.ones(len(cc.verts), int); rm[used] = np.arange(len(used))
    F = rm[cc.faces[cloth_t]]; mats_used = sorted(set(cc.mat[cloth_t])); mr = {m: i for i, m in enumerate(mats_used)}
    M2 = np.array([mr[m] for m in cc.mat[cloth_t]]); names = [cc.material_names[m] for m in mats_used]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    write_skinned_garment(out_path, mh, newC, F, cc.uv[cloth_t], M2, names, WIo, WVo, mesh_name="SK_Outfit")
    np.save(out_path.replace(".fbx", "_mapped_skin.npy"), mapped[sk_v])
    log("written", out_path, names)
    return dict(path=out_path, V=newC, F=F, uv=cc.uv[cloth_t], mat=M2, materials=names, WI=WIo, WV=WVo, body=mh, stats=stats)
