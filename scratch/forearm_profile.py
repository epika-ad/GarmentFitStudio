"""forearm_profile.py <run dir> [side r|l]: in the Unreal idle, forearm skin radius vs sleeve inner radius along the forearm."""
import sys, os, glob, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.core import qa, uepose
    from garmentfit.ops.checks import remap_weights
    run = sys.argv[1]; s = sys.argv[2] if len(sys.argv) > 2 else "r"
    body = worker.call("load_body", os.environ.get("BODYF") or Library().files("Officials (O06)")["body"])
    hb = worker.call("load_body", glob.glob(run + "/*_body_hidden.fbx")[0]); hwi, hwv, _ = remap_weights(hb, body); u = np.unique(hb.faces)
    z = np.load(run + "/debug_fit.npz"); G = z["GR"]; F = z["F"][z["keep"]]; D = uepose.load("output/pilot/o10_pose.json", body)[0] if not os.environ.get("REST") else np.tile(np.eye(4), (len(body.bones), 1, 1))
    S = qa.skin(D, hb.verts[u], hwi[u], hwv[u]); Gp = qa.skin(D, G, z["TI"], z["TW"]); bix = {n: i for i, n in enumerate(body.bones)}
    W = lambda n: (D[bix[n]] @ np.r_[body.rest[bix[n]][:3, 3], 1])[:3]
    wr, el = W("hand_" + s), W("lowerarm_" + s); L = np.linalg.norm(el - wr); ax = (el - wr) / L
    bn = np.array(body.bones)[hwi[u, 0]].astype(str); fa = np.array([b.startswith("lowerarm") and b.endswith("_" + s) for b in bn])
    P = S[fa]; h = (P - wr) @ ax; r = np.linalg.norm((P - wr) - np.outer(h, ax), axis=1)
    used = np.unique(F); Q = Gp[used]; hq = (Q - wr) @ ax; rq = np.linalg.norm((Q - wr) - np.outer(hq, ax), axis=1)
    sl = (rq < 0.10) & (hq > -0.03) & (hq < L + 0.02)
    print("forearm %s %.1f cm; sleeve cloth from %.1f cm above the wrist" % (s, 100 * L, 100 * hq[sl].min()))
    for lo in range(-2, int(100 * L), 4):
        m = (h * 100 >= lo) & (h * 100 < lo + 4); mq = sl & (hq * 100 >= lo) & (hq * 100 < lo + 4)
        if m.sum(): print("  %3d..%3d cm: skin r max %.1f | sleeve r min %s" % (lo, lo + 4, 100 * r[m].max(), "%.1f" % (100 * rq[mq].min()) if mq.sum() else "none"))
    # sleeve tube centre vs forearm axis per slice (only sleeve-weighted cloth: points whose top bone is an arm bone of this side)
    tb = np.array(body.bones)[z["TI"][used, 0]].astype(str); armc = np.array([b.startswith(("lowerarm", "upperarm", "hand")) and b.endswith("_" + s) for b in tb])
    print("sleeve centre offset from the forearm axis (arm-weighted cloth only):")
    for lo in range(0, int(100 * L), 4):
        mq = armc & (hq * 100 >= lo) & (hq * 100 < lo + 4)
        if mq.sum() > 10:
            c = (Q[mq] - wr) - np.outer(hq[mq], ax); off = c.mean(0)
            print("  %3d..%3d cm: offset %.1f cm, tube radius %.1f..%.1f" % (lo, lo + 4, 100 * np.linalg.norm(off), 100 * np.linalg.norm(c - off, axis=1).min(), 100 * np.linalg.norm(c - off, axis=1).max()))
    # rest pose: same numbers
