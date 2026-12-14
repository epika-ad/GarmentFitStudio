import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    import trimesh
    from garmentfit.io import worker
    C, run = sys.argv[1], sys.argv[2]
    body = worker.call("load_body", "input/newpeople/%s_body.fbx" % C)
    z = np.load(run + "/debug_fit.npz"); G = z["GR"]; F = z["F"][z["keep"]]
    bix = {n: i for i, n in enumerate(body.bones)}; n1 = body.rest[bix["neck_01"]][:3, 3]
    V = body.verts; r = np.linalg.norm((V - n1)[:, :2], axis=1)
    zone = (r > 0.05) & (r < 0.22) & (V[:, 2] > n1[2] - 0.14)
    idx = np.where(zone)[0]; tm = trimesh.Trimesh(G, F, process=False)
    up = np.tile([0, 0, 1.0], (len(idx), 1)); hit = tm.ray.intersects_any(V[idx] + up * 0.001, up)
    exp = idx[~hit]
    print(C, "neck_01 z %.3f | shoulder-zone body verts %d, with NO cloth above them %d" % (n1[2], len(idx), len(exp)))
    if len(exp):
        print("  exposed: r %.1f-%.1f cm, z %.3f-%.3f (%.1f-%.1f cm below neck_01)" % (100 * r[exp].min(), 100 * r[exp].max(), V[exp, 2].min(), V[exp, 2].max(), 100 * (n1[2] - V[exp, 2].max()), 100 * (n1[2] - V[exp, 2].min())))
        for lo, hi in ((0.05, 0.08), (0.08, 0.12), (0.12, 0.16), (0.16, 0.22)):
            m = (r[exp] >= lo) & (r[exp] < hi); print("   r %2d-%2d cm: %d exposed" % (100 * lo, 100 * hi, m.sum()))
