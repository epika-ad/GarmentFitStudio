"""fezhair18.py IN OUT C: push the fez's lower wall outward only where the scalp (in-game) is closer than C cm, in the hair area (not the forehead)."""
import sys, numpy as np; sys.path.insert(0, ".")
from scipy.spatial import cKDTree
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.io.fbx_write import write_skinned_garment
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
    IN, OUTF, C = sys.argv[1], sys.argv[2], float(sys.argv[3])
    f = worker.call("load_body", D + IN); ob = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/oldslim/old_body.fbx")
    Hf = f.rest[f.bones.index("head")]; Mi = np.linalg.inv(Hf); L = (f.verts @ Mi[:3, :3].T + Mi[:3, 3]) * 100
    c = np.load(D + "fezclr.npz"); SV = c["OV"] + np.array([-1.5, 0, 0]); SN = c["ON"]; T = cKDTree(SV)
    # fez axis: direction maximising the flat top
    best = None
    for th in np.radians(np.arange(0, 41, 1.0)):
        for ph in np.radians(np.arange(0, 360, 5.0)):
            a = np.array([np.cos(th), np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph)]); h = L @ a; n = (h > h.max() - 0.3).sum()
            if best is None or n > best[0]: best = (n, a)
    a = best[1]; h = L @ a; hmin, hmax = h.min(), h.max(); H = hmax - hmin
    bottom = h < hmin + 0.35 * H
    cen = L[~bottom].mean(0); cen = cen - a * ((cen @ a) - hmin)              # axis point at brim height
    e1 = np.cross(a, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1)
    def az(P): R = (P - cen) - np.outer((P - cen) @ a, a); return np.arctan2(R @ e2, R @ e1), R
    # dense wall samples
    FF = f.faces; bw = np.random.default_rng(0).dirichlet([1, 1, 1], size=(len(FF), 40)); P = np.einsum("fkj,fjc->fkc", bw, L[FF]).reshape(-1, 3)
    t = (P @ a - hmin) / H; ang, R = az(P); rad = np.linalg.norm(R, axis=1)
    _, i = T.query(P); clr = np.einsum("ij,ij->i", P - SV[i], SN[i])
    fn = np.cross(L[FF[:, 1]] - L[FF[:, 0]], L[FF[:, 2]] - L[FF[:, 0]]); fc = L[FF].mean(1); _, fr_ = az(fc)
    outer_f = np.einsum("ij,ij->i", fn, fr_) > 0; outer = np.repeat(outer_f, bw.shape[1])
    print("outer-wall faces %d of %d" % (outer_f.sum(), len(FF)))
    wall = (t > 0.02) & (t < 0.8) & outer
    bk = outer & (t < 0.3) & (P[:, 1] > 3); print("back lower wall: clearance to scalp p5 %.2f p50 %.2f p95 %.2f; nearest scalp x %.1f..%.1f y %.1f..%.1f" % (*np.percentile(clr[bk], [5, 50, 95]), SV[i][bk, 0].min(), SV[i][bk, 0].max(), SV[i][bk, 1].min(), SV[i][bk, 1].max()))
    hair = (SV[i][:, 1] > -2.0) & (SV[i][:, 0] < 13.5)                          # hair-loss groom: back and lower sides, bald on top and front
    CB = float(sys.argv[4]) if len(sys.argv) > 4 else C; Cv = np.where(SV[i][:, 1] > 2.0, CB, C)
    need = np.where(wall & hair & (clr < Cv), (Cv - clr) / np.clip(1 - t, 0.2, 1), 0.0)
    NB = 72; bins = ((ang + np.pi) / (2 * np.pi) * NB).astype(int) % NB
    d = np.zeros(NB); np.maximum.at(d, bins, need)
    k = np.array([1, 2, 3, 4, 3, 2, 1], float); k /= k.sum()                 # smooth around the rim
    dpad = np.r_[d[-3:], d, d[:3]]; ds = np.maximum(np.convolve(dpad, k, "valid"), 0)
    ds = np.maximum(ds, np.convolve(np.r_[ds[-3:], ds, ds[:3]], k, "valid") * 0.0)
    print("C %.1f cm: wall samples closer than C in the hair area: %d; push max %.2f cm, mean over pushed bins %.2f, bins pushed %d/72" % (C, int((need > 0).sum()), ds.max(), ds[ds > 0.01].mean() if (ds > 0.01).any() else 0, int((ds > 0.01).sum())))
    print("push by azimuth (deg: cm):", " ".join("%d:%.2f" % (int(b * 5 - 180), v) for b, v in enumerate(ds) if v > 0.01))
    # move bottom-band verts radially outward
    va, VR = az(L); vb = ((va + np.pi) / (2 * np.pi) * NB) % NB; b0 = np.floor(vb).astype(int) % NB; fr = vb - np.floor(vb)
    dv = ds[b0] * (1 - fr) + ds[(b0 + 1) % NB] * fr
    tv = (L @ a - hmin) / H; wv = np.clip(1 - tv / 0.35, 0, 1) * bottom      # full at the brim, fades out up the band
    L2 = L + (VR / np.linalg.norm(VR, axis=1, keepdims=True)) * (dv * wv)[:, None]
    _, i2 = T.query(P := np.einsum("fkj,fjc->fkc", bw, L2[FF]).reshape(-1, 3)); clr2 = np.einsum("ij,ij->i", P - SV[i2], SN[i2])
    print("after: hair-area wall samples closer than C: %d (min clearance %.2f), verts moved %d, max move %.2f cm" % (int((wall & hair & (clr2 < C)).sum()), clr2[wall & hair].min(), int((dv * wv > 0.01).sum()), (dv * wv).max()))
    bad = wall & hair & (clr2 < C); print("still close: t quartiles %s, clr quartiles %s, y range %.1f..%.1f, x range %.1f..%.1f" % (np.round(np.percentile(t[bad], [10, 50, 90]), 2), np.round(np.percentile(clr2[bad], [5, 50, 95]), 2), P[bad, 1].min(), P[bad, 1].max(), P[bad, 0].min(), P[bad, 0].max()) if bad.any() else "none")
    G = (L2 / 100) @ Hf[:3, :3].T + Hf[:3, 3]
    hb = ob.bones.index("head"); WI = np.full((len(G), 1), hb, np.int32); WV = np.ones((len(G), 1), np.float32)
    uv = f.uv if f.uv is not None else np.zeros((len(f.faces), 3, 2), np.float32)
    write_skinned_garment(D + OUTF, ob, G, f.faces, uv, f.mat, f.material_names, WI, WV, mesh_name="SK_Fez_OldIsmail_Fit"); print("wrote", OUTF)
