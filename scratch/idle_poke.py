"""idle_poke.py <run dir> [pose json]: skin of the hidden body that is OUTSIDE the cloth in the real Unreal idle, per body region
(nearest cloth point + its outward normal; only skin within 4 cm of cloth counts: skin far from any cloth is meant to show)."""
import sys, os, glob, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from scipy.spatial import cKDTree
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.core import qa, uepose
    from garmentfit.core.weightrules import dominant
    from garmentfit.ops.checks import remap_weights
    run = sys.argv[1]; pose = sys.argv[2] if len(sys.argv) > 2 else "output/pilot/o10_pose.json"
    body = worker.call("load_body", os.environ.get("BODYF") or Library().files("Officials (O06)")["body"])
    hb = worker.call("load_body", glob.glob(os.path.join(run, "*_body_hidden.fbx"))[0]); hwi, hwv, _ = remap_weights(hb, body)
    z = np.load(os.path.join(run, "debug_fit.npz")); G = z["GR"]; F = z["F"][z["keep"]]
    D = uepose.load(pose, body)[0]
    S = qa.skin(D, hb.verts[np.unique(hb.faces)], hwi[np.unique(hb.faces)], hwv[np.unique(hb.faces)]); Gp = qa.skin(D, G, z["TI"], z["TW"])
    used = np.unique(F); n = np.zeros_like(Gp); fn = np.cross(Gp[F[:, 1]] - Gp[F[:, 0]], Gp[F[:, 2]] - Gp[F[:, 0]])
    for k in range(3): np.add.at(n, F[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    # orient normals outward: away from the body skeleton (nearest bone line ~ nearest skin)
    cen = cKDTree(S); _, js = cen.query(Gp[used]); flip = ((Gp[used] - S[js]) * n[used]).sum(1) < 0; n[used[flip]] *= -1
    t = cKDTree(Gp[used]); d, j = t.query(S); g = used[j]; side = ((S - Gp[g]) * n[g]).sum(1)
    out = (d < 0.04) & (side > 0.002)
    bn = np.array(body.bones)[dominant(hb) if False else hwi[np.unique(hb.faces), 0]].astype(str)
    sw = lambda p: np.array([b.startswith(p) for b in bn])
    reg = {"forearm": sw("lowerarm"), "hand": sw("hand"), "upper arm": sw("upperarm"), "neck/torso": sw(("spine", "neck", "clavicle", "pelvis")), "legs/feet": sw(("thigh", "calf", "foot", "ball"))}
    print("skin outside the cloth in the Unreal idle: total %d of %d" % (out.sum(), len(S)))
    for k, m in reg.items(): print("  %-12s %4d" % (k, (out & m).sum()))
    if os.environ.get("WHERE"):
        bix = {n: i for i, n in enumerate(body.bones)}; Wj = lambda n: (D[bix[n]] @ np.r_[body.rest[bix[n]][:3, 3], 1])[:3]
        for k in ("forearm", "neck/torso", "legs/feet"):
            m = out & reg[k]
            if not m.sum(): continue
            P = S[m]
            if k == "forearm":
                dw = np.minimum(np.linalg.norm(P - Wj("hand_l"), axis=1), np.linalg.norm(P - Wj("hand_r"), axis=1))
                print("  forearm: cm from the wrist joint %s, outside by mm %s" % (np.percentile(100 * dw, [0, 50, 100]).round(1), np.percentile(1000 * side[m], [50, 100]).round(1)))
            else:
                print("  %s: z %s cm, y %s cm, x %s cm, outside by mm %s" % (k, np.percentile(100 * P[:, 2], [0, 50, 100]).round(0), np.percentile(100 * P[:, 1], [0, 50, 100]).round(0), np.percentile(100 * P[:, 0], [0, 50, 100]).round(0), np.percentile(1000 * side[m], [50, 100]).round(1)))
