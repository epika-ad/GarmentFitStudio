"""cuff_rays.py <body fbx> <run dir> [side]: in the Unreal idle, forearm/wrist skin with NO cloth outside it (ray from the arm axis)."""
import sys, glob, os, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    import trimesh
    from garmentfit.io import worker
    from garmentfit.core import qa, uepose
    from garmentfit.ops.checks import remap_weights
    bf, run = sys.argv[1:3]; s = sys.argv[3] if len(sys.argv) > 3 else "r"
    body = worker.call("load_body", bf)
    hb = worker.call("load_body", glob.glob(run + "/*_body_hidden.fbx")[0]); hwi, hwv, _ = remap_weights(hb, body); u = np.unique(hb.faces)
    z = np.load(run + "/debug_fit.npz"); G = z["GR"]; F = z["F"][z["keep"]]; D = uepose.load("output/pilot/o10_pose.json", body)[0]
    S = qa.skin(D, hb.verts[u], hwi[u], hwv[u]); Gp = qa.skin(D, G, z["TI"], z["TW"]); bix = {n: i for i, n in enumerate(body.bones)}
    Wj = lambda n: (D[bix[n]] @ np.r_[body.rest[bix[n]][:3, 3], 1])[:3]
    wr, el = Wj("hand_" + s), Wj("lowerarm_" + s); ax = (el - wr) / np.linalg.norm(el - wr)
    h = (S - wr) @ ax; rad = (S - wr) - np.outer(h, ax); r = np.linalg.norm(rad, axis=1)
    sel = np.where((h > -0.03) & (h < 0.15) & (r < 0.08) & (r > 1e-4))[0]; dirs = rad[sel] / r[sel, None]; org = wr + np.outer(h[sel], ax)
    tm = trimesh.Trimesh(Gp, F, process=False); locs, ri, _ = tm.ray.intersects_location(org, dirs, multiple_hits=True)
    far = np.zeros(len(sel)); np.maximum.at(far, ri, np.linalg.norm(locs - org[ri], axis=1)); vis = far < r[sel] + 0.001
    print("forearm/wrist skin points: %d, with no cloth outside them: %d" % (len(sel), vis.sum()))
    for lo in (-3, 0, 3, 6, 9, 12):
        m = (h[sel] * 100 >= lo) & (h[sel] * 100 < lo + 3); print("  %3d..%3d cm above the wrist: %d of %d uncovered" % (lo, lo + 3, (vis & m).sum(), m.sum()))
    # where around the arm (angle) are the uncovered points 6-15 cm up; and is the sleeve there at all (cloth radius on that side)
    m = vis & (h[sel] > 0.06)
    if m.sum():
        ref = np.cross(ax, [0, 0, 1.0]); ref /= np.linalg.norm(ref); ref2 = np.cross(ax, ref)
        ang = np.degrees(np.arctan2(dirs @ ref2, dirs @ ref)); print("  angle of the uncovered upper points:", np.round(ang[m]).astype(int).tolist())
        bk = np.array([0, 1.0, 0]) - ax * ax[1]; bk /= np.linalg.norm(bk)
        print("  'back' (+Y) direction angle: %d" % round(float(np.degrees(np.arctan2(bk @ ref2, bk @ ref)))))
        print("  their skin radius cm:", np.round(100 * r[sel][m], 1).tolist())
