"""tuck_face.py <run> <face.fbx> <face_dump.json> <pose.json> <out.json>: neck tuck for one character's face against a fitted
garment; verifies the result in rest, head poses and the Unreal idle, then writes per-LOD engine moves."""
import sys, os, json, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.core import qa, uepose
    from garmentfit.core.necktuck import tuck
    from garmentfit.core.fitgates import neck_outside_collar
    from garmentfit.core.weightrules import remap_to_body, _sparse
    from scipy.spatial import cKDTree
    run, facef, dumpj, posej, out = sys.argv[1:6]
    body = worker.call("load_body", os.environ.get("BODYF") or Library().files("Officials (O06)")["body"])
    fv, ff = worker.call("load_face", facef, body); FWI, FWV = _sparse(remap_to_body(worker.call("load_body", facef), body), 8)
    z = np.load(run + "/debug_fit.npz"); G = z["GR"]; F = z["F"][z["keep"]]; TI, TW = z["TI"], z["TW"]
    bix = {n: i for i, n in enumerate(body.bones)}; n1 = body.rest[bix["neck_01"]][:3, 3]; hd = body.rest[bix["head"]][:3, 3]
    poses = {"rest": np.tile(np.eye(4), (len(body.bones), 1, 1))}; poses.update({k: qa.fk(body, v) for k, v in qa.HEAD_POSES.items()})
    poses["unreal idle"] = uepose.load(posej, body)[0]
    print("before", neck_outside_collar(body, G, F, TI, TW, fv, FWI, FWV, poses))
    mv = np.zeros_like(fv)
    def _smooth_mv():   # 14 Nov (user: "neck is crazy"): ring-by-ring tuck moves left ridges and folds on the neck; Laplacian-smooth the
        import scipy.sparse as _sp   # move field over the face mesh (face guard fixed), then report the collar check again
        _n = len(fv); _E = np.vstack([ff[:, [0, 1]], ff[:, [1, 2]], ff[:, [2, 0]]])
        _A = _sp.coo_matrix((np.ones(2 * len(_E)), (np.r_[_E[:, 0], _E[:, 1]], np.r_[_E[:, 1], _E[:, 0]])), shape=(_n, _n)).tocsr(); _A.data[:] = 1
        _deg = np.maximum(np.asarray(_A.sum(1)).ravel(), 1); _reg = np.linalg.norm(mv, axis=1) > 1e-4
        for _ in range(3): _reg = _reg | (_A @ _reg.astype(float) > 0)
        _fg = ((fv - (hd + np.array([0, 0, 0.06])))[:, 1] < -0.03) & (fv[:, 2] > hd[2] - 0.09); _fix = _fg | ~_reg
        for _ in range(int(os.environ["TUCK_SMOOTH"])):
            _avg = (_A @ mv) / _deg[:, None]; mv[~_fix] = 0.5 * mv[~_fix] + 0.5 * _avg[~_fix]
        print("tuck smoothed (%s passes, %d points): collar check now %s" % (os.environ["TUCK_SMOOTH"], int((~_fix).sum()), neck_outside_collar(body, G, F, TI, TW, fv + mv, FWI, FWV, poses)))
    for it in range(0 if os.environ.get("NO_NECK_TUCK") else 3):   # repeat: smoothing can leave a few points just outside; 14 Nov: NO_NECK_TUCK for open collars (O13's step under the jaw)
        m = tuck(fv + mv, G, F, n1, hd - n1, gap=float(__import__("os").environ.get("TUCKGAP", "0.004")) + 0.002 * it); mv += m
        res = neck_outside_collar(body, G, F, TI, TW, fv + mv, FWI, FWV, poses); print("after pass", it + 1, res)
        if all(100.0 * b / max(1, n) < 2.0 for b, n in res.values()): break
    if os.environ.get("TUCK_SMOOTH") and os.environ.get("TUCK_SMOOTH_STAGE") == "pre":
        _smooth_mv()
        for it in range(3):   # the smoothing lets a few points drift back out: tuck only those again (small moves, no new ridges)
            m = tuck(fv + mv, G, F, n1, hd - n1, gap=float(os.environ.get("TUCKGAP", "0.004")) + 0.002 * it); mv += m
            res = neck_outside_collar(body, G, F, TI, TW, fv + mv, FWI, FWV, poses); print("after re-tuck", it + 1, res)
            if all(100.0 * b / max(1, n) < 2.0 for b, n in res.values()): break
    if os.environ.get("TUCK_BACK_DEG"):   # 15 Nov (crowd 04, user: "what the fuck is this"): the tuck pulled the throat in behind the open
        _d0 = float(os.environ["TUCK_BACK_DEG"])   # shirt collar and left a flat skin plane with a jagged edge. With the front of the collar
        _q = fv - n1; _rel = np.degrees(np.arctan2(np.abs(_q[:, 0]), -_q[:, 1]))   # moved off the skin, only the back half of the neck
        _w = np.clip((_rel - _d0) / 25.0, 0, 1); _w = _w * _w * (3 - 2 * _w)            # (more than TUCK_BACK_DEG from the front) is tucked
        print("tuck back only: %d neck points at the front left in place" % int(((_w < 1) & (np.linalg.norm(mv, axis=1) > 1e-3)).sum()))
        mv *= _w[:, None]
        print("collar check with the front untucked:", neck_outside_collar(body, G, F, TI, TW, fv + mv, FWI, FWV, poses))
    # 12 Nov: the neck tuck never moves the face itself (a high collar band at jaw height pulled W03's mouth and chin in by 3 cm)
    rel0 = fv - (hd + np.array([0, 0, 0.06])); face_guard = (fv[:, 2] > hd[2] - 0.09) & (rel0[:, 1] < -0.03)
    if (np.linalg.norm(mv[face_guard], axis=1) > 0.001).any():
        print("face guard: %d face points kept in place (neck tuck had moved them up to %.1f cm)" % ((np.linalg.norm(mv[face_guard], axis=1) > 0.001).sum(), 100 * np.linalg.norm(mv[face_guard], axis=1).max()))
    _fe = float(os.environ.get("GUARD_FEATHER", "0"))   # 14 Nov: a hard guard left a visible step under the jaw (O13); ease the
    if _fe > 0 and face_guard.any():                      # neck moves to zero over _fe metres before the guarded face points
        _dg = cKDTree(fv[face_guard]).query(fv)[0]; _w = np.clip(_dg / _fe, 0.0, 1.0); _w = _w * _w * (3 - 2 * _w)
        print("guard feather: %d neck points eased within %.1f cm of the face" % (int(((_w < 1) & ~face_guard & (np.linalg.norm(mv, axis=1) > 0.001)).sum()), 100 * _fe))
        mv *= _w[:, None]
    mv[face_guard] = 0
    # 13 Nov: the MetaHuman face mesh runs down over the trapezius and upper chest; beyond the neck (r > 7 cm) the neck check above
    # never looks, and on Tripo jackets that skin stood outside the collar as a beige flap. Every such point outside the cloth
    # (a ray from the neck axis at its own height hits cloth nearer than it) goes SHGAP inside that cloth.
    if not __import__('os').environ.get('NO_SHOULDER_TUCK'):
        import trimesh as _tm
        SHG = float(__import__('os').environ.get('SHGAP', '0.006')); P = fv + mv
        r_ = np.linalg.norm((P - n1)[:, :2], axis=1); cand = np.where((r_ > float(__import__('os').environ.get('SH_RMIN', '0.06'))) & (P[:, 2] < n1[2] + 0.03) & ~face_guard)[0]
        if len(cand):
            org = np.c_[np.full(len(cand), n1[0]), np.full(len(cand), n1[1]), P[cand, 2]]; dr = P[cand] - org; dr[:, 2] = 0
            dist = np.linalg.norm(dr, axis=1); dr /= dist[:, None] + 1e-9
            locs, ri, _ = _tm.Trimesh(G, F, process=False).ray.intersects_location(org, dr, multiple_hits=True)
            hit = np.full(len(cand), np.inf)
            if len(ri):
                dh = np.linalg.norm((locs - org[ri])[:, :2], axis=1)
                _mh = float(os.environ.get('SH_MINHIT', '0'))   # 15 Nov (cape officials' throat band): cloth found INSIDE the neck (nearer the
                if _mh > 0: dh = np.where(dh < _mh, np.inf, dh)  # neck axis than SH_MINHIT) is hidden anyway; tucking the throat behind it
                np.minimum.at(hit, ri, dh)                       # sank the throat and showed those collar pieces as a band
            hit_dz = np.zeros(len(cand))                                   # how far below its own height the collar was found
            _ld = float(__import__('os').environ.get('SH_LOOKDOWN', '0'))   # 14 Nov (Isa's crew neck): hem points just ABOVE a low collar
            if _ld > 0:                                                    # see no cloth at their own height; look 1..2 cm lower too
                for _dz in np.arange(0.01, _ld + 1e-6, 0.01):
                    miss = ~np.isfinite(hit)
                    if not miss.any(): break
                    o2 = org[miss].copy(); o2[:, 2] -= _dz
                    l2, r2, _ = _tm.Trimesh(G, F, process=False).ray.intersects_location(o2, dr[miss], multiple_hits=True)
                    if len(r2):
                        h2 = np.full(miss.sum(), np.inf); np.minimum.at(h2, r2, np.linalg.norm((l2 - o2[r2])[:, :2], axis=1)); hit[np.where(miss)[0]] = h2
                        hit_dz[np.where(miss)[0][np.isfinite(h2)]] = _dz
            out_ = np.isfinite(hit) & (dist > hit - SHG) & (hit - dist < 0.08)
            newd = np.maximum(hit - SHG, 0.03); k = cand[out_]
            mv[k] += (dr[out_] * (newd[out_] - dist[out_])[:, None])
            _ang = np.degrees(np.arctan2(dr[out_][:, 0], -dr[out_][:, 1])); _thr = (np.abs(_ang) < 40) & (P[k, 2] > n1[2] - 0.01)
            print("shoulder tuck: %d points moved, %d of them at the front of the throat (max %.1f cm there)" % (len(k), int(_thr.sum()), 100 * float(np.abs((newd[out_] - dist[out_])[_thr]).max()) if _thr.any() else 0.0))
            if os.environ.get('SH_TUCKDOWN'):   # 14 Nov: a hem point found ABOVE the collar edge also goes down under it (no notch)
                _dn = hit_dz[out_] > 0; mv[k[_dn], 2] -= hit_dz[out_][_dn] + float(os.environ['SH_TUCKDOWN'])
                print('tuck down: %d hem points above the collar edge moved under it' % int(_dn.sum()))
            print('shoulder tuck: %d face-mesh points beyond the neck drawn inside the cloth (max %.1f mm)' % (len(k), 1000 * (np.abs(newd[out_] - dist[out_]).max() if len(k) else 0)))
    wrap_push = None
    if os.environ.get("WRAP"):            # head wrap: skull / ear skin outside the wrap goes WRAPGAP inside it (face opening excluded)
        import trimesh
        Wz = np.load(os.environ["WRAP"]); WTM = trimesh.Trimesh(Wz["G"], Wz["F"], process=False); hj = body.rest[bix["head"]][:3, 3]; cen = hj + np.array([0, 0, 0.06])
        if os.environ.get("FACEREF"):   # shared body, own face (officials): head reference from the face's crown, like scarf_gen.py
            crown_ = fv[:, 2].max(); hj = np.array([hj[0], hj[1], crown_ - 0.155]); cen = np.array([hj[0], hj[1], crown_ - 0.095])
        WGAP = float(os.environ.get("WRAPGAP", "0.004"))   # clearance under the wrap (12 Nov: women 0.012, the crown poked in Play at 4 mm)
        def wrap_push(P):
            """extra move (fit space) that puts every covered head point WGAP inside the wrap"""
            rel = P - cen; rr = np.linalg.norm(rel, axis=1); u = rel / rr[:, None]; ex = np.zeros_like(P)
            head = P[:, 2] > hj[2] - 0.05
            opening = (rel @ np.array([0, -1.0, 0]) > 0.02) & (rel[:, 2] < 0.07) & (rel[:, 2] > -0.12) & (np.abs(rel[:, 0]) < 0.075)
            idx = np.where(head)[0]
            if not len(idx): return ex, 0
            locs, ri, _ = WTM.ray.intersects_location(np.repeat(cen[None], len(idx), 0), u[idx], multiple_hits=True)
            first = np.full(len(idx), np.inf)
            if len(ri): np.minimum.at(first, ri, np.linalg.norm(locs - cen, axis=1))
            # covered head: WGAP clearance; inside the face-opening box only points with cloth BETWEEN them and the head centre
            # (skin outside the scarf, 12 Nov W01 forehead-crown patch) are pulled in, the open face itself stays
            op = opening[idx]; brow = P[idx, 2] > hj[2] + 0.07          # the face itself (below the brow) is never moved by the wrap
            outw = np.isfinite(first) & np.where(op, brow & (rr[idx] > first), rr[idx] > first - WGAP)
            idx_c = idx[~op]
            k = idx[outw]; ex[k] = u[k] * ((first[outw] - WGAP) - rr[k])[:, None]
            # 12 Nov: the crown is always under the wrap and never seen: pull every crown point (above the brow, outside the face
            # opening) at least CROWN_IN toward the head centre, also where a ray slips through a seam of the AI mesh and finds no cloth
            CIN = float(os.environ.get("CROWN_IN", "0.02")); cr = idx_c[(P[idx_c, 2] > hj[2] + 0.07)]
            need = np.maximum(0, CIN + (ex[cr] * u[cr]).sum(1)); ex[cr] -= u[cr] * need[:, None]
            return ex, int(outw.sum())
        ex, n = wrap_push(fv + mv); mv += ex
        print("wrap tuck: %d head points drawn inside the wrap" % n)
    if os.environ.get("TUCK_SMOOTH") and os.environ.get("TUCK_SMOOTH_STAGE", "post") == "post": _smooth_mv()
    if os.environ.get("SAVE_FIT"): np.save(os.environ["SAVE_FIT"], fv + mv)
    # engine LODs: map their vertices into fit space and take the move of the nearest FBX face vertex
    J = json.load(open(posej)); ref_l = J["ref_local"]; ref = {}
    def comp(n):
        if n in ref: return ref[n]
        M = uepose._m(ref_l[n]["t"]); p = ref_l[n]["parent"]; ref[n] = (comp(p) @ M) if p in ref_l else M; return ref[n]
    names = [n for n in body.bones if n in ref_l]; [comp(n) for n in names]
    s, R, t = uepose._umeyama(np.array([ref[n][:3, 3] for n in names]), np.array([body.rest[body.bones.index(n)][:3, 3] for n in names]))
    # engine face mesh space = the FBX file's own (un-aligned) face space: register them by ICP, then the moves (made on the
    # aligned face) are rotated back by load_face's alignment and the registration
    fb = worker.call("load_body", facef); Q = fb.verts
    A = 0.01 * R; D = json.load(open(dumpj)); L0 = np.array(D["lods"][0])   # cm -> m and the axis mirror only (the scale s came from the officials skeleton)
    P = L0 @ A.T; T = Q.mean(0) - P.mean(0); Rr = np.eye(3); qt = cKDTree(Q)
    for it in range(30):
        X = P @ Rr.T + T; dd, j = qt.query(X)
        s2, R2, t2 = uepose._umeyama(X, Q[j]); Rr = R2 @ Rr; T = R2 @ T + t2
    X = P @ Rr.T + T; dd, j0 = qt.query(X); print("engine LOD0 -> FBX face: median %.2f mm, max %.2f mm" % (1000 * np.median(dd), 1000 * dd.max()))
    # the aligned face fv = Ral (Q - fn1) + bn1 -> a move m in fit space is Ral^-1 m in FBX space
    Ral = np.linalg.lstsq(Q - Q.mean(0), fv - fv.mean(0), rcond=None)[0].T
    Mq = mv @ np.linalg.inv(Ral).T                       # moves in FBX face space
    Bk = np.linalg.inv(Rr @ A)                           # FBX face space -> engine local (cm)
    lods = []
    for L in D["lods"]:
        X = np.array(L) @ (Rr @ A).T + T; dd, j = qt.query(X)
        print("lod verts %d: nearest FBX vertex median %.2f mm, max %.2f mm" % (len(X), 1000 * np.median(dd), 1000 * dd.max()))
        if wrap_push is not None:   # 12 Nov: each LOD tucked under the wrap on its OWN vertices (Play renders the face at LOD1; LOD1 points
            # took the move of their nearest LOD0 point, and the crown still poked through the scarf)
            Pf = (X - Q.mean(0)) @ Ral.T + fv.mean(0) + mv[j]          # this LOD's points in the aligned fit space, already tucked
            ex, n = wrap_push(Pf); print("  lod %d: %d more head points drawn inside the wrap" % (len(lods), n))
            lods.append(((Mq[j] + ex @ np.linalg.inv(Ral).T) @ Bk.T).tolist())
        else:
            lods.append((Mq[j] @ Bk.T).tolist())
    json.dump(dict(path=D["path"], lods=lods), open(out, "w")); print("written", out)
