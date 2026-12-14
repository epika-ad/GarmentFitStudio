"""Move a Character Creator outfit onto a MetaHuman body without reshaping it (proportions and pose may differ).
1) bone-by-bone map: every CC bone is rotated, moved and scaled along its length onto the matching MetaHuman bone;
   CC body skin and outfit follow with the CC skin weights (linear blend of the per-bone maps);
2) residual: each cloth point keeps its exact offset from the mapped CC skin and sits at the same spot on the MetaHuman body;
3) weights from the MetaHuman body at that spot. Writes an FBX on the MetaHuman skeleton.
usage: cc_to_mh_outfit.py <cc.fbx> <mh_body.fbx> <out.fbx> <skin materials,...> <cloth materials,...> [extra_offset_mm]"""
import os, sys, numpy as np
sys.path.insert(0, ".")
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from garmentfit.io import worker
from garmentfit.io.fbx_write import write_skinned_garment
from garmentfit.core import qa
from garmentfit.core.cleanup import final_collide

# (cc bone, cc child, mh bone, mh child)
PAIRS = [("CC_Base_Pelvis", "CC_Base_Waist", "pelvis", "spine_01"), ("CC_Base_Waist", "CC_Base_Spine01", "spine_01", "spine_03"),
         ("CC_Base_Spine01", "CC_Base_Spine02", "spine_03", "spine_05"), ("CC_Base_Spine02", "CC_Base_NeckTwist01", "spine_05", "neck_01"),
         ("CC_Base_NeckTwist01", "CC_Base_Head", "neck_01", "head")]
if os.environ.get("TORSO_RIGID"):                  # whole torso as one piece (pelvis..head), so tops and trousers stay joined
    PAIRS = [("CC_Base_Pelvis", "CC_Base_Head", "pelvis", "head")]
for s, S in (("l", "L"), ("r", "R")):
    PAIRS += [("CC_Base_%s_Clavicle" % S, "CC_Base_%s_Upperarm" % S, "clavicle_" + s, "upperarm_" + s),
              ("CC_Base_%s_Upperarm" % S, "CC_Base_%s_Forearm" % S, "upperarm_" + s, "lowerarm_" + s),
              ("CC_Base_%s_Forearm" % S, "CC_Base_%s_Hand" % S, "lowerarm_" + s, "hand_" + s),
              ("CC_Base_%s_Hand" % S, "CC_Base_%s_Mid1" % S, "hand_" + s, "middle_01_" + s),
              ("CC_Base_%s_Thigh" % S, "CC_Base_%s_Calf" % S, "thigh_" + s, "calf_" + s),
              ("CC_Base_%s_Calf" % S, "CC_Base_%s_Foot" % S, "calf_" + s, "foot_" + s),
              ("CC_Base_%s_Foot" % S, "CC_Base_%s_ToeBase" % S, "foot_" + s, "ball_" + s)]


def rot_between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    return Rot.from_rotvec(v / np.linalg.norm(v) * np.arccos(np.clip(c, -1, 1))).as_matrix()


def bone_maps(cc, mh):
    cb = {n: i for i, n in enumerate(cc.bones)}; mb = {n: i for i, n in enumerate(mh.bones)}
    P = lambda b, i: b.rest[i][:3, 3]
    maps = {}
    for a, ac, m, mc in PAIRS:
        if a not in cb or ac not in cb or m not in mb or mc not in mb:
            continue
        dc = P(cc, cb[ac]) - P(cc, cb[a]); dm = P(mh, mb[mc]) - P(mh, mb[m])
        R = rot_between(dc, dm); s = float(np.clip(np.linalg.norm(dm) / max(np.linalg.norm(dc), 1e-6), 0.75, 1.3))
        if os.environ.get("NECK_RIGID") and a in ("CC_Base_NeckTwist01", "CC_Base_Spine02"):
            s = 1.0  # collars and neckbands keep their size: never stretch them along a longer MetaHuman neck
        # scale along the bone only; across the bone keep the CC size (cloth thickness and body girth stay his)
        u = dc / np.linalg.norm(dc); Sm = np.eye(3) + (s - 1) * np.outer(u, u)
        A = R @ Sm; maps[cb[a]] = (A, P(cc, cb[a]), P(mh, mb[m]))
    # every other CC bone uses its nearest mapped ancestor
    full = {}
    for i in range(len(cc.bones)):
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


if __name__ == "__main__":
    ccf, mhf, outf, skin_mats, cloth_mats = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(","), sys.argv[5].split(",")
    extra = float(sys.argv[6]) / 1000 if len(sys.argv) > 6 else 0.0
    cc = worker.call("load_body", ccf); mh = worker.call("load_body", mhf)
    if os.environ.get("CC_JOINT_FIX"):              # CC rigs that do not sit in their mesh (Isa: elbows 10 cm off): these joints from the skin weights
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from cc_joints_from_weights import estimate
        est = estimate(cc)
        for j in os.environ["CC_JOINT_FIX"].split(","):
            if j in est and j in cc.bones:
                i = cc.bones.index(j); print("joint %s moved %.1f cm to the mesh" % (j, 100 * np.linalg.norm(cc.rest[i][:3, 3] - est[j]))); cc.rest[i][:3, 3] = est[j]
    full = bone_maps(cc, mh)
    mapped = apply_maps(cc.verts, cc.w_idx, cc.w_val, full)
    skin_t = np.isin(cc.mat, [cc.material_names.index(n) for n in skin_mats if n in cc.material_names])
    cloth_t = np.isin(cc.mat, [cc.material_names.index(n) for n in cloth_mats if n in cc.material_names])
    sk_v = np.unique(cc.faces[skin_t]); d, _ = cKDTree(mh.verts).query(mapped[sk_v])
    print("mapped CC skin vs MetaHuman body: median %.1f mm, 90%% %.1f mm, max %.1f mm" % (1000 * np.median(d), 1000 * np.percentile(d, 90), 1000 * d.max()))
    tmS = trimesh.Trimesh(mapped, cc.faces[skin_t], process=False); tmM = trimesh.Trimesh(mh.verts, mh.faces, process=False)
    used = np.unique(cc.faces[cloth_t]); C = mapped[used]
    cp, dist, tid = trimesh.proximity.closest_point(tmS, C)
    NS, sh1 = outward(qa.mesh_normals(mapped, cc.faces[skin_t]), mapped, cc, cc.faces[skin_t]); trS = cc.faces[skin_t][tid]
    bS = trimesh.triangles.points_to_barycentric(mapped[trS], cp)
    nS = (NS[trS] * bS[..., None]).sum(1); nS /= np.linalg.norm(nS, axis=1, keepdims=True) + 1e-12
    off = C - cp; dn = (off * nS).sum(1); dt = off - dn[:, None] * nS
    print("cloth offset from skin: median %.1f mm, negative share %.3f (CC normals outward %.2f)" % (1000 * np.median(dn), np.mean(dn < 0), sh1))
    dn = np.maximum(dn, 0.001)                       # cloth is never inside the skin
    mp, mdist, mtid = trimesh.proximity.closest_point(tmM, cp)
    NM, sh2 = outward(qa.mesh_normals(mh.verts, mh.faces), mh.verts, mh, mh.faces); trM = mh.faces[mtid]; print("MH normals outward %.2f" % sh2); bM = trimesh.triangles.points_to_barycentric(mh.verts[trM], mp)
    nM = (NM[trM] * bM[..., None]).sum(1); nM /= np.linalg.norm(nM, axis=1, keepdims=True) + 1e-12
    newC = mp + nM * (dn + extra)[:, None] + dt
    if os.environ.get("BONE_ONLY"):                  # outfit is the outer surface itself: keep its shape, only follow the bones
        newC = C.copy(); print("bone-only transfer: outfit shape kept as is")
    print("cloth points %d: skin spot moved median %.1f mm, 90%% %.1f mm, max %.1f mm" % (len(C), 1000 * np.median(mdist), 1000 * np.percentile(mdist, 90), 1000 * mdist.max()))
    WIo = -np.ones((len(C), 6), np.int32); WVo = np.zeros((len(C), 6), np.float32)
    for k in range(len(C)):
        acc = {}
        for c in range(3):
            v = trM[k, c]
            for j in range(mh.w_idx.shape[1]):
                if mh.w_idx[v, j] >= 0 and mh.w_val[v, j] > 0: acc[mh.w_idx[v, j]] = acc.get(mh.w_idx[v, j], 0) + bM[k, c] * mh.w_val[v, j]
        top = sorted(acc.items(), key=lambda x: -x[1])[:6]; s = sum(w for _, w in top) or 1
        for j, (bi, w) in enumerate(top): WIo[k, j] = bi; WVo[k, j] = w / s
    # layering: inner layers never come out through outer layers (LAYERS env: inner..outer material names)
    import os
    order = [x for x in os.environ.get("LAYERS", "").split(",") if x]
    if order:
        rm0 = -np.ones(len(cc.verts), int); rm0[used] = np.arange(len(used))
        FF = rm0[cc.faces[cloth_t]]; MM = np.array([cc.material_names[m] for m in cc.mat[cloth_t]])
        btree = cKDTree(mh.verts)
        for oi in range(len(order) - 1, 0, -1):
            outer = FF[MM == order[oi]]
            if len(outer) == 0: continue
            tmO = trimesh.Trimesh(newC, outer, process=False); NO = qa.mesh_normals(newC, outer)
            # orient each outer normal away from the body
            _, bj = btree.query(newC); away = newC - mh.verts[bj]; NO = np.where((np.sum(NO * away, 1) < 0)[:, None], -NO, NO)
            for ii in range(oi):
                inner_v = np.unique(FF[MM == order[ii]])
                if len(inner_v) == 0: continue
                # only where the outer layer really covers the point: a ray from the point toward the body must hit the outer layer
                _, bjj = btree.query(newC[inner_v]); inward = mh.verts[bjj] - newC[inner_v]
                ln = np.linalg.norm(inward, axis=1, keepdims=True); inward = inward / np.maximum(ln, 1e-9)
                hit = np.zeros(len(inner_v), bool); depth = np.zeros(len(inner_v))
                locs, ri, _ = tmO.ray.intersects_location(newC[inner_v], inward, multiple_hits=False)
                if len(ri):
                    dd_ = np.linalg.norm(locs - newC[inner_v][ri], axis=1); ok_ = dd_ < 0.03
                    hit[ri[ok_]] = True; depth[ri[ok_]] = dd_[ok_]
                bad = hit
                newC[inner_v[bad]] += inward[bad] * (depth[bad] + 0.003)[:, None]
                print("layer %s under %s: %d points pulled in" % (order[ii], order[oi], int(bad.sum())))
    pin0 = qa.poke(mh, newC, WIo, WVo, {})
    mhc = mh                                         # collision body: the MetaHuman body, plus the face mesh's neck when COLLIDE_EXTRA=<face.fbx>
    if os.environ.get("COLLIDE_EXTRA"):
        import dataclasses
        fa = worker.call("load_body", os.environ["COLLIDE_EXTRA"]); zcut = mh.rest[mh.bones.index("neck_01")][2, 3] + 0.07
        keepf = (fa.verts[fa.faces][:, :, 2] < zcut).all(1); fv = np.unique(fa.faces[keepf]); rmf = -np.ones(len(fa.verts), int); rmf[fv] = np.arange(len(fv)) + len(mh.verts)
        _, nj = cKDTree(mh.verts).query(fa.verts[fv])
        mhc = dataclasses.replace(mh, verts=np.vstack([mh.verts, fa.verts[fv]]), faces=np.vstack([mh.faces, rmf[fa.faces[keepf]]]),
                                  w_idx=np.vstack([mh.w_idx, mh.w_idx[nj]]), w_val=np.vstack([mh.w_val, mh.w_val[nj]]))
        print("collision body + face neck: %d face triangles below %.1f cm" % (keepf.sum(), 100 * zcut))
    if not os.environ.get("NO_COLLIDE"):          # NO_COLLIDE=1: no collision pushes at all (diagnostics, or bodies that fit inside the clothes)
        newC = final_collide(newC, mhc, margin=0.003, iters=6, log=lambda *a: None)
    if os.environ.get("ARM_TUBES"):                   # widen each sleeve slice evenly around the MetaHuman arm bone where the arm is thicker
        mb = {n: i for i, n in enumerate(mh.bones)}; MV = mh.verts; mdom = np.array([mh.bones[i] for i in mh.w_idx[:, 0]])
        for side in "lr":
            for a, b, keys in (("upperarm_" + side, "lowerarm_" + side, ("upperarm_" + side,)), ("lowerarm_" + side, "hand_" + side, ("lowerarm_" + side,))):
                p0 = mh.rest[mb[a]][:3, 3]; p1 = mh.rest[mb[b]][:3, 3]; ax = p1 - p0; L = np.linalg.norm(ax); ax = ax / L
                def tr(P):
                    t = (P - p0) @ ax / L; rad = (P - p0) - np.outer(t * L, ax); return t, rad, np.linalg.norm(rad, axis=1)
                pre = a.split("_")[0]; sv = np.array([d.startswith(pre) and d.endswith("_" + side) for d in mdom]); ts, _, rs = tr(MV[sv])
                S_ = side.upper(); seg = "Upperarm" if a.startswith("upperarm") else "Forearm"
                ccdom = np.array([cc.bones[i] for i in cc.w_idx[used, 0]])
                onarm = np.array([d.startswith("CC_Base_%s_%s" % (S_, seg)) or (seg == "Forearm" and d.startswith("CC_Base_%s_Elbow" % S_)) for d in ccdom])
                tc, radc, rc = tr(newC); cand = (tc > 0.0) & (tc < 1.0) & onarm
                if cand.sum() < 30: continue
                _, rads, _ = tr(MV[sv]); bins = np.linspace(0.05, 0.95, 10); mids = 0.5 * (bins[1:] + bins[:-1])
                sh = np.zeros((len(bins) - 1, 3))
                for j in range(len(bins) - 1):
                    ms = (ts >= bins[j]) & (ts < bins[j + 1]); mc = cand & (tc >= bins[j]) & (tc < bins[j + 1])
                    if ms.sum() > 5 and mc.sum() > 5: sh[j] = rads[ms].mean(0) - radc[mc].mean(0)
                shp = np.stack([np.interp(tc[cand], mids, sh[:, k]) for k in range(3)], 1)
                newC[cand] += shp; tc, radc, rc = tr(newC)
                print("sleeve %s: centred, shift up to %.1f mm" % (a, 1000 * np.linalg.norm(sh, axis=1).max()))
                kk = np.ones(len(bins) - 1)
                for j in range(len(bins) - 1):
                    ms = (ts >= bins[j]) & (ts < bins[j + 1]); mc = cand & (tc >= bins[j]) & (tc < bins[j + 1])
                    if ms.sum() > 5 and mc.sum() > 5:
                        kk[j] = max(1.0, (np.percentile(rs[ms], 98) + 0.008) / max(np.percentile(rc[mc], 5), 1e-3))
                kk = np.convolve(np.r_[kk[0], kk, kk[-1]], [0.25, 0.5, 0.25], mode="valid")
                f = np.interp(tc[cand], 0.5 * (bins[1:] + bins[:-1]), kk)
                newC[cand] = p0 + np.outer(tc[cand] * L, ax) + radc[cand] * f[:, None]
                print("sleeve %s: widened up to x%.2f" % (a, kk.max()))
    if os.environ.get("POKE_PUSH"):
        from garmentfit.core.cleanup import body_poke_push
        rm1 = -np.ones(len(cc.verts), int); rm1[used] = np.arange(len(used)); F1 = rm1[cc.faces[cloth_t]]
        for _ in range(3):
            newC = body_poke_push(newC, F1, np.ones(len(F1), bool), mhc, margin=0.004, log=print)
        newC = final_collide(newC, mhc, margin=0.003, iters=4, log=lambda *a: None)
    if os.environ.get("SEAM_WELD_CM"):             # close seam gaps between separate cloth pieces (open edges facing another piece), e.g. Tripo armholes
        import scipy.sparse as sp_
        from scipy.sparse.csgraph import connected_components
        rmw = -np.ones(len(cc.verts), int); rmw[used] = np.arange(len(used)); Fw = rmw[cc.faces[cloth_t]]
        E = np.sort(np.vstack([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1); ue, cnt = np.unique(E, axis=0, return_counts=True); bv = np.unique(ue[cnt == 1])
        A = sp_.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(newC), len(newC))); _, lab = connected_components(A, directed=False)
        tb = cKDTree(newC[bv]); lim = float(os.environ["SEAM_WELD_CM"]) / 100; mid = newC.copy(); hits = 0
        for k, v in enumerate(bv):
            for j in tb.query_ball_point(newC[v], lim):
                u = bv[j]
                if lab[u] != lab[v]:
                    mid[v] = 0.5 * (newC[v] + newC[u]) if hits == 0 or True else mid[v]; hits += 1; break
        newC = mid; print("seam weld: %d open-edge points pulled to the facing piece" % hits)
    pin = qa.poke(mh, newC, WIo, WVo, {})
    print("cloth points inside the MetaHuman body at rest: %d -> %d after a 3 mm push" % (pin0, pin))
    rm = -np.ones(len(cc.verts), int); rm[used] = np.arange(len(used))
    F = rm[cc.faces[cloth_t]]; mats_used = sorted(set(cc.mat[cloth_t])); mr = {m: i for i, m in enumerate(mats_used)}
    M2 = np.array([mr[m] for m in cc.mat[cloth_t]]); names = [cc.material_names[m] for m in mats_used]
    write_skinned_garment(outf, mh, newC, F, cc.uv[cloth_t], M2, names, WIo, WVo, mesh_name="SK_Outfit")
    np.save(outf.replace(".fbx", "_mapped_skin.npy"), mapped[sk_v])
    print("written", outf, names)
