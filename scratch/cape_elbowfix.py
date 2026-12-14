"""cape_elbowfix.py <Oxx> [<Oxx> ...] (16 Nov): the NorthCape cape officials (O03, O13, O17) showed flat cream strips of the cape
at both elbows in the game idle: cape points 9-20 cm away from the forearm carried forearm weight and were dragged by it.

Only skin weights change. Forearm/hand/wrist weight on a point fades with its distance from the forearm (elbow joint lowerarm_<s>
-> hand_<s>, both from the file's node hierarchy): kept fully below D_KEEP, gone beyond D_ZERO, smoothstep between. Points within
D_HAND of the hand/finger joints are not touched. The removed weight goes to the bone mix of the cloth around the point (harmonic fill
from the surrounding points that carry no forearm weight: upper arm/clavicle/spine near the arm, pelvis/spine/thigh at the cape hem;
16 Nov test: giving it to the upper arm only left 13-16 cm strips where forearm-weighted hem points sit in pelvis-weighted cloth).
The change is smoothed over changed neighbours (PASSES passes, sleeve points held at zero change), then the new weights are smoothed
over a BAND_RINGS-ring band around the changed points (BAND_PASSES passes, sleeve/hand points fixed), renormalised, max 8 bones.

The FBX is patched, not rewritten: only the Indexes/Weights arrays of the existing skin clusters differ, every other node (geometry,
UVs, normals, materials, texture paths, skeleton, bind pose, mesh name) is byte-identical. Writes <O>_NorthCapeHug_elbowfix.fbx next to
the original, check_elbowfix/*.png renders and elbowfix.json numbers. Offline only; the original files are not touched."""
import sys, os, json
import numpy as np
sys.path.insert(0, ".")

D_KEEP, D_ZERO, D_HAND = float(os.environ.get("D_KEEP", 0.09)), float(os.environ.get("D_ZERO", 0.14)), 0.05
PASSES = int(os.environ.get("PASSES", 4))
BAND_RINGS, BAND_PASSES = int(os.environ.get("BAND_RINGS", 3)), int(os.environ.get("BAND_PASSES", 8))
MAXINF = 8
FORE = ("lowerarm", "hand", "wrist", "index", "middle", "ring", "pinky", "thumb")   # wrist_inner/outer_<s> are children of hand_<s>
HANDB = ("hand", "wrist", "index", "middle", "ring", "pinky", "thumb")
FINGERS = ("index", "middle", "ring", "pinky", "thumb")
POSE = "output/pilot/o10_pose.json"
ROOT = "output/capehug"


def segd(P, a, c):
    ab = c - a; t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def clusters(top):
    from scratch.fbx_patch import find
    out = []
    for n in find(top, "Objects").kids:
        if n.name == "Deformer" and len(n.props) > 2 and n.props[2] == b"Cluster":
            ix = next(k for k in n.kids if k.name == "Indexes"); wt = next(k for k in n.kids if k.name == "Weights")
            out.append((n.props[1].split(b"\x00\x01")[0].decode(), ix, wt))
    return out


def adjacency(F, nv):
    import scipy.sparse as sp
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(nv, nv)).tocsr()
    A.data[:] = 1
    return A


def joints(b):
    """every node's bind position in fit space, and its parent's name"""
    J = {h.name: (b.to_fit @ h.world)[:3, 3] for h in b.nodes}
    P = {h.name: (b.nodes[h.parent].name if h.parent >= 0 else None) for h in b.nodes}
    return J, P


def harmonic_profile(V, A, W, fore_all, log=print):
    """per point: the non-forearm bone mix of the surrounding cloth. Points with (almost) no forearm weight keep their own mix;
    the forearm-weighted ones get the harmonic interpolation (uniform graph Laplacian) of the mixes around them."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu
    from scipy.spatial import cKDTree
    nv = len(V)
    X = W.copy(); X[:, fore_all] = 0
    known = W[:, fore_all].sum(1) < 0.05
    X[known] /= X[known].sum(1, keepdims=True)
    U = np.nonzero(~known)[0]
    # forearm-weighted patches that touch no clean cloth (tiny islands): nearest clean point
    Auu = A[U][:, U]; nc, lab = connected_components(Auu, directed=False)
    touch = np.zeros(nc, bool); touch[lab[np.asarray((A[U][:, np.nonzero(known)[0]]).sum(1)).ravel() > 0]] = True
    lone = U[~touch[lab]]
    if len(lone):
        K = np.nonzero(known)[0]; _, j = cKDTree(V[K]).query(V[lone]); X[lone] = X[K[j]]; known[lone] = True
        U = np.nonzero(~known)[0]
    Auu = A[U][:, U].tocsc(); deg = np.asarray(A[U].sum(1)).ravel()
    M = (sp.diags(deg) - Auu).tocsc()
    rhs = A[U][:, np.nonzero(known)[0]] @ X[known]
    X[U] = splu(M).solve(np.ascontiguousarray(rhs))
    X = np.clip(X, 0, None); X /= np.maximum(X.sum(1, keepdims=True), 1e-12)
    return X, len(lone)


def fix_weights(V, F, names, W, J, P, log=print):
    nv, nc = W.shape
    A = adjacency(F, nv)
    fore_all = [c for c, n in enumerate(names) if n.split("_")[0] in FORE and n[-2:] in ("_l", "_r")]
    T, nlone = harmonic_profile(V, A, W, fore_all, log)
    delta = np.zeros_like(W); prot = np.zeros(nv, bool); r_all = np.zeros(nv); info = dict(lone_patch_points=nlone)
    for s in ("l", "r"):
        fore = [c for c, n in enumerate(names) if n.endswith("_" + s) and n.split("_")[0] in FORE]
        d = segd(V, J["lowerarm_" + s], J["hand_" + s])
        segs = [(J[P[n]], J[n]) for n in J if n.endswith("_" + s) and n.split("_")[0] in FINGERS and P[n] in J]
        dh = np.min([np.linalg.norm(V - J["hand_" + s], axis=1)] + [segd(V, a, c) for a, c in segs], axis=0)
        t = np.clip((d - D_KEEP) / (D_ZERO - D_KEEP), 0, 1); keep = 1 - t * t * (3 - 2 * t)
        hand_prot = (dh < D_HAND) & (d > D_KEEP) & (W[:, fore].sum(1) > 0)
        keep[dh < D_HAND] = 1.0                                  # near the hand: nothing changes
        prot |= (d <= D_KEEP) | (dh < D_HAND)
        old = W[:, fore]; new = old * keep[:, None]; r = (old - new).sum(1); r_all += r
        delta[:, fore] += new - old
        delta += r[:, None] * T                                  # the freed weight: the bone mix of the cloth around the point
        to = (r[:, None] * T).sum(0); top = np.argsort(-to)[:6]
        info["moved_weight_" + s] = round(float(r.sum()), 2); info["hand_protected_" + s] = int(hand_prot.sum())
        info["moved_to_" + s] = {names[c]: round(float(to[c]), 1) for c in top if to[c] > 0.5}
        log("%s: %d points lose forearm weight (%.1f total) -> %s; %d hand-protected" % (
            s, int((r > 1e-9).sum()), r.sum(), info["moved_to_" + s], int(hand_prot.sum())))
    C = (r_all > 1e-9) & ~prot
    nbr_ok = (C | prot).astype(float)                            # average over changed and protected (zero-change) neighbours only
    cnt = A @ nbr_ok
    for _ in range(PASSES):                                      # smooth the change only
        nb = (A @ (delta * nbr_ok[:, None])) / np.maximum(cnt, 1)[:, None]
        upd = C & (cnt > 0)
        delta[upd] = 0.5 * delta[upd] + 0.5 * nb[upd]
    Wn = np.clip(W + delta, 0, None)
    # the original weights have hard seams inside the cape (a forearm-weighted patch next to pelvis-weighted cloth); in the 9-14 cm
    # band the fade keeps part of that seam, so the new weights are also smoothed over a band of BAND_RINGS rings around the changed
    # points (sleeve/hand points held fixed). Measured on O03: max elongation in the idle 13.8 -> 4.4 cm (right elbow).
    R = C.copy()
    for _ in range(BAND_RINGS):
        R |= (A @ R.astype(float)) > 0
    R &= ~prot
    deg = np.asarray(A.sum(1)).ravel()
    for _ in range(BAND_PASSES):
        nb = (A @ Wn) / np.maximum(deg, 1)[:, None]
        Wn[R] = 0.5 * Wn[R] + 0.5 * nb[R]
    info["band_points"] = int(R.sum())
    Wn[Wn < 5e-4] = 0
    over = (Wn > 0).sum(1) > MAXINF
    if over.any():
        o = np.argsort(-Wn[over], 1)[:, MAXINF:]; sub = Wn[over]; np.put_along_axis(sub, o, 0, 1); Wn[over] = sub
    Wn /= Wn.sum(1, keepdims=True)
    changed = np.abs(Wn - W).max(1) > 1e-6
    Wn[~changed] = W[~changed]                                   # untouched points keep their exact original weights
    info["capped_to_8"] = int(over.sum())
    return Wn, changed, info


def lbs(Dm, V, W):
    M = np.einsum("nc,cij->nij", W, Dm)
    return np.einsum("nij,nj->ni", M[:, :3, :3], V) + M[:, :3, 3]


def tri_elong(V0, V1, F):
    """per triangle: largest growth of an edge (posed - rest length), metres"""
    out = np.zeros(len(F))
    for a, c in ((0, 1), (1, 2), (2, 0)):
        out = np.maximum(out, np.linalg.norm(V1[F[:, a]] - V1[F[:, c]], axis=1) - np.linalg.norm(V0[F[:, a]] - V0[F[:, c]], axis=1))
    return out


def tri_stretch(V0, V1, F):
    """per triangle: max over its edges of posed/rest length (edges under 1 mm at rest ignored)"""
    out = np.zeros(len(F))
    for a, c in ((0, 1), (1, 2), (2, 0)):
        r0 = np.linalg.norm(V0[F[:, a]] - V0[F[:, c]], axis=1); r1 = np.linalg.norm(V1[F[:, a]] - V1[F[:, c]], axis=1)
        out = np.maximum(out, np.where(r0 > 1e-3, r1 / np.maximum(r0, 1e-9), 0))
    return out


def same_tree(a, b, path=""):
    """structural equality of two node trees, skipping cluster Indexes/Weights; returns a list of differences"""
    diffs = []
    if a.name != b.name or len(a.props) != len(b.props) or len(a.kids) != len(b.kids):
        return [path + "/" + a.name + " shape"]
    for x, y in zip(a.props, b.props):
        if isinstance(x, np.ndarray):
            if not (isinstance(y, np.ndarray) and x.dtype == y.dtype and np.array_equal(x, y)):
                diffs.append(path + "/" + a.name + " array")
        elif type(x) is not type(y) or x != y:
            diffs.append(path + "/" + a.name + " prop")
    is_cluster = a.name == "Deformer" and len(a.props) > 2 and a.props[2] == b"Cluster"
    for k1, k2 in zip(a.kids, b.kids):
        if is_cluster and k1.name in ("Indexes", "Weights") and k1.name == k2.name:
            continue
        diffs += same_tree(k1, k2, path + "/" + a.name)
    return diffs


def run(O, mh, Dm_mh, vis_mask, log=print):
    from scratch.fbx_patch import read_nodes, find
    from garmentfit.io.fbx_write import write_nodes
    from garmentfit.io.fbx_read import load_body
    d = os.path.join(ROOT, "%s_NorthCapeHug" % O); src = os.path.join(d, "%s_NorthCapeHug.fbx" % O)
    dst = os.path.join(d, "%s_NorthCapeHug_elbowfix.fbx" % O)
    top, ver = read_nodes(src)
    geo = next(n for n in find(top, "Objects").kids if n.name == "Geometry")
    nv = len(next(k for k in geo.kids if k.name == "Vertices").props[0]) // 3
    cl = clusters(top); names = [c[0] for c in cl]
    W = np.zeros((nv, len(cl)))
    for c, (_, ix, wt) in enumerate(cl):
        W[ix.props[0], c] = wt.props[0]
    b = load_body(src)
    assert len(b.verts) == nv
    J, P = joints(b)
    V, F = b.verts, b.faces
    Wn, changed, info = fix_weights(V, F, names, W, J, P, log)
    empty = [names[c] for c in range(len(names)) if not (Wn[:, c] > 0).any()]
    assert not empty, "clusters would be empty: %s" % empty
    for c, (_, ix, wt) in enumerate(cl):
        idx = np.nonzero(Wn[:, c] > 0)[0]
        ix.props[0] = idx.astype(np.int32); wt.props[0] = Wn[idx, c].astype(np.float64)
    write_nodes(dst, top, ver)

    # ---- the new file: everything but the cluster weights identical
    t0, _ = read_nodes(src); t1, _ = read_nodes(dst)
    diffs = sum((same_tree(x, y) for x, y in zip(t0, t1)), []) + ([] if len(t0) == len(t1) else ["top count"])
    b2 = load_body(dst)
    ident = dict(tree_diffs=diffs[:5], verts=bool(np.array_equal(b.verts, b2.verts)), faces=bool(np.array_equal(b.faces, b2.faces)),
                 uv=bool(np.array_equal(b.uv, b2.uv)), mat=bool(np.array_equal(b.mat, b2.mat)), material_names=b2.material_names,
                 mesh_name=b2.mesh_name, bones_same=sorted(b.bones) == sorted(b2.bones),
                 nodes_same=[h.name for h in b.nodes] == [h.name for h in b2.nodes])
    W2 = np.zeros_like(Wn); bi2 = {n: i for i, n in enumerate(b2.bones)}; cix = {n: c for c, n in enumerate(names)}
    for k in range(b2.w_idx.shape[1]):
        ok = b2.w_idx[:, k] >= 0
        cols = np.array([cix[b2.bones[i]] for i in b2.w_idx[ok, k]])
        W2[np.nonzero(ok)[0], cols] = b2.w_val[ok, k]
    ident["weights_readback_maxdiff"] = float(np.abs(W2 - Wn).max())

    # ---- idle pose check (linear blend skinning, game idle from o10_pose.json)
    mix = {n: i for i, n in enumerate(mh.bones)}
    Dm = np.array([Dm_mh[mix[n]] for n in names])
    P0 = lbs(Dm, V, W); P1 = lbs(Dm, V, Wn)
    s0, s1 = tri_stretch(V, P0, F), tri_stretch(V, P1, F)
    e0, e1 = tri_elong(V, P0, F), tri_elong(V, P1, F)
    # body for the poke check: the MetaHuman body posed the same way, only skin the cape is meant to show
    B = lbs_body(mh, Dm_mh)
    from scipy.spatial import cKDTree
    from garmentfit.core.qa import mesh_normals
    BN = mesh_normals(B, mh.faces); kt = cKDTree(B)
    def poke(Pp, sel):
        dd, j = kt.query(Pp[sel]); return int(((dd < 0.05) & (np.sum((Pp[sel] - B[j]) * BN[j], 1) < -0.002) & vis_mask[j]).sum())
    res = dict(info=info, identical=ident, changed_total=int(changed.sum()), sides={})
    for s in ("l", "r"):
        el = J["lowerarm_" + s]
        near = np.linalg.norm(V - el, axis=1) < 0.30
        side = (V[:, 0] > 0) == (s == "l")
        tri = (near & side)[F].all(1)
        dfore = segd(V, el, J["hand_" + s])
        cape = tri & (dfore[F].min(1) > D_KEEP)              # the cape layer: off the sleeve
        fore = [c for c, n in enumerate(names) if n.endswith("_" + s) and n.split("_")[0] in FORE]
        dtw = np.minimum(segd(V, J["lowerarm_twist_02_" + s], J["lowerarm_twist_01_" + s]), segd(V, J["lowerarm_twist_01_" + s], J["hand_" + s]))
        sel = near & side
        q = lambda a: [round(float(a.max()), 2), round(float(np.percentile(a, 99)), 3)]
        res["sides"][s] = dict(
            tris=int(tri.sum()), stretch_max_p99_before=q(s0[tri]), stretch_max_p99_after=q(s1[tri]),
            cape_tris=int(cape.sum()), cape_stretch_max_p99_before=q(s0[cape]), cape_stretch_max_p99_after=q(s1[cape]),
            tris_over_1_5_before=int((s0[tri] > 1.5).sum()), tris_over_1_5_after=int((s1[tri] > 1.5).sum()),
            elong_max_cm_before=round(100 * float(e0[tri].max()), 1), elong_max_cm_after=round(100 * float(e1[tri].max()), 1),
            tris_elong_over_3cm_before=int((e0[tri] > 0.03).sum()), tris_elong_over_3cm_after=int((e1[tri] > 0.03).sum()),
            fore_over_0_1_beyond_14cm_before=int(((dfore > 0.14) & (W[:, fore].sum(1) > 0.1)).sum()),
            fore_over_0_1_beyond_14cm_after=int(((dfore > 0.14) & (Wn[:, fore].sum(1) > 0.1)).sum()),
            changed_verts=int((changed & side).sum()),
            dragged_12cm_task_measure_before=int(((dtw > 0.12) & (W[:, fore].sum(1) > 0.1)).sum()),
            dragged_12cm_task_measure_after=int(((dtw > 0.12) & (Wn[:, fore].sum(1) > 0.1)).sum()),
            dragged_12cm_elbow_hand_before=int(((dfore > 0.12) & (W[:, fore].sum(1) > 0.1)).sum()),
            dragged_12cm_elbow_hand_after=int(((dfore > 0.12) & (Wn[:, fore].sum(1) > 0.1)).sum()),
            poke_near_elbow_before=poke(P0, sel), poke_near_elbow_after=poke(P1, sel),
            max_shift_cm_vs_original_idle=round(100 * float(np.linalg.norm(P1[sel] - P0[sel], axis=1).max()), 1))
    res["global_stretch_max_p99_before"] = [round(float(s0.max()), 2), round(float(np.percentile(s0, 99)), 3)]
    res["global_stretch_max_p99_after"] = [round(float(s1.max()), 2), round(float(np.percentile(s1, 99)), 3)]
    res["fbx"] = dst
    json.dump(res, open(os.path.join(d, "elbowfix.json"), "w"), indent=1)
    return res, dict(V=V, F=F, uv=b.uv, W=W, Wn=Wn, names=names, Dm=Dm, J=J, d=d, P0=P0, P1=P1)


def lbs_body(mh, Dm_mh):
    from garmentfit.core.qa import skin
    return skin(Dm_mh, mh.verts, mh.w_idx, mh.w_val)


def render(ctx, mh, Dm_mh, hid, log=print):
    """check_elbowfix/: rest, arms_forward, sit (as the fit's own check/), the game idle, and both elbows in the idle before/after"""
    import cv2
    from garmentfit.core import qa
    from garmentfit.render.render import Renderer, sheet
    d = ctx["d"]; out = os.path.join(d, "check_elbowfix"); os.makedirs(out, exist_ok=True)
    O = os.path.basename(d).split("_")[0]
    im = cv2.imdecode(np.fromfile(os.path.join(d, "textures", "%s_NorthCapeHug_D.png" % O), np.uint8), cv2.IMREAD_COLOR)
    tex = cv2.cvtColor(cv2.resize(im, (2048, 2048), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    V, F, uv, Wn, names = ctx["V"], ctx["F"], ctx["uv"], ctx["Wn"], ctx["names"]
    mix = {n: i for i, n in enumerate(mh.bones)}
    hb_idx = np.array([mix[n] for n in hid.bones])
    hb_dense = lambda Dm_: Dm_[hb_idx]
    R = Renderer((560, 840))

    def save(key, img):
        p = os.path.join(out, key + ".png"); cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(p)

    def scene(Dm_mh_, Wg):
        R.clear_items()
        from garmentfit.core.qa import skin
        R.add(skin(hb_dense(Dm_mh_), hid.verts, hid.w_idx, hid.w_val), hid.faces)
        Dm_g = np.array([Dm_mh_[mix[n]] for n in names])
        R.add(lbs(Dm_g, V, Wg), F, uv=uv, image=tex)
    I = np.tile(np.eye(4), (len(mh.bones), 1, 1))
    scene(I, Wn); save("rest", sheet([R.shot(v) for v in ("front", "side", "back", "threequarter")], label="Rest pose (elbow fix)"))
    for pn in ("arms_forward", "sit"):
        Dm_ = qa.fk(mh, qa.POSES[pn]); scene(Dm_, Wn)
        save(pn, sheet([R.shot(v) for v in ("front", "threequarter")], label=pn.replace("_", " ").capitalize() + " (elbow fix)"))
    scene(Dm_mh, Wn); save("idle", sheet([R.shot(v) for v in ("front", "side", "back", "threequarter")], label="Game idle (elbow fix)"))
    shots = []
    for tag, Wg in (("before", ctx["W"]), ("after", Wn)):
        scene(Dm_mh, Wg)
        row = []
        for s, eye in (("l", (1.0, 0.0, 0.0)), ("r", (-1.0, 0.0, 0.0))):
            el = (Dm_mh[mix["lowerarm_" + s]] @ np.r_[mh.rest[mix["lowerarm_" + s]][:3, 3], 1])[:3]
            row += [R.shot(eye, center=el, half_h=0.25), R.shot("front", center=el, half_h=0.25), R.shot("back", center=el, half_h=0.25)]
        shots.append(sheet(row, label="Idle elbows %s: left side/front/back, right side/front/back" % tag))
    save("idle_elbows_before_after", np.vstack(shots))
    R.clear_items()
    return out


if __name__ == "__main__":
    from garmentfit.io.fbx_read import load_body
    from garmentfit.library import Library
    from garmentfit.core import uepose
    from scipy.spatial import cKDTree
    mh = load_body(Library().files("Officials (O06)")["body"])
    Dm_mh, pinfo = uepose.load(POSE, mh); print("idle pose", pinfo)
    do_render = os.environ.get("RENDER", "1") == "1"
    for O in sys.argv[1:]:
        hid = load_body(os.path.join(ROOT, "%s_NorthCapeHug" % O, "%s_NorthCapeHug_body_hidden.fbx" % O))
        dd, _ = cKDTree(hid.verts).query(mh.verts); vis = dd < 1e-6
        res, ctx = run(O, mh, Dm_mh, vis, log=lambda m: print(O, m, flush=True))
        print(O, json.dumps({k: v for k, v in res.items() if k != "info"}, indent=None))
        if do_render:
            print(O, "renders:", render(ctx, mh, Dm_mh, hid), flush=True)
