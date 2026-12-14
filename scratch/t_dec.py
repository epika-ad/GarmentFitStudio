import sys, time, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.core.decimate import decimate
if __name__ == "__main__":
    t = time.time(); g = worker.call("load_garment", "testdata/unpacked/G03_dapper_don/Meshy_AI_The_Dapper_Don_20261109_texture_fbx/Meshy_AI_The_Dapper_Don_20261109_texture.fbx"); print("read %.1fs" % (time.time() - t), g.faces.shape)
    t = time.time(); V, F, uv, m = decimate(g.verts, g.faces, g.uv, g.mat, 80000); print("decimate %.1fs" % (time.time() - t), V.shape, F.shape)
    np.savez("scratch/dapper_dec.npz", V=V, F=F, uv=uv, m=m, V0=g.verts, F0=g.faces, uv0=g.uv)
    # UV check: sample texture colour at triangle centroids before/after
    import cv2
    tex = cv2.imread(g.textures["diffuse"]); H, W = tex.shape[:2]
    def samp(u): c = u.mean(1); x = np.clip((c[:, 0] % 1) * (W - 1), 0, W - 1).astype(int); y = np.clip((1 - c[:, 1] % 1) * (H - 1), 0, H - 1).astype(int); return tex[y, x].astype(float)
    from scipy.spatial import cKDTree
    c0 = g.verts[g.faces].mean(1); c2 = V[F].mean(1); _, nn = cKDTree(c0).query(c2)
    d = np.abs(samp(uv) - samp(g.uv[nn])).mean(1)
    print("colour diff per triangle: median %.1f, p95 %.1f, >40: %.2f%%" % (np.median(d), np.percentile(d, 95), 100 * (d > 40).mean()))
