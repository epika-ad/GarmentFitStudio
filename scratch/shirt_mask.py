# shirt_mask.py <fit dir> <out.npy> [thr]: per garment vertex True = dark cloth (jacket) / False = bright cloth (shirt), from the colour
# texture at the faces' UVs (mean of the 3 corners + centre); a vertex is "shirt" when most of its faces are bright
import sys, glob, numpy as np, cv2; sys.path.insert(0, ".")
R, out = sys.argv[1:3]; thr = float(sys.argv[3]) if len(sys.argv) > 3 else 150
d = np.load(R + "/debug_fit.npz", allow_pickle=True); G, F, keep, uv = d["GR"], d["F"], d["keep"], d["uv"]
im = cv2.imread(glob.glob(R + "/textures/*_D.png")[0], cv2.IMREAD_GRAYSCALE); H, W = im.shape
def samp(u): x = np.clip((u[..., 0] % 1) * W, 0, W - 1).astype(int); y = np.clip((1 - u[..., 1] % 1) * H, 0, H - 1).astype(int); return im[y, x].astype(float)
fb = (samp(uv[:, 0]) + samp(uv[:, 1]) + samp(uv[:, 2]) + samp(uv.mean(1))) / 4
bright = fb > thr
nb = np.zeros(len(G)); nt = np.zeros(len(G)); np.add.at(nb, F[keep].ravel(), np.repeat(bright[keep], 3)); np.add.at(nt, F[keep].ravel(), 1)
jacket = ~(nb > 0.5 * np.maximum(nt, 1))
np.save(out, jacket); print("faces bright %d of %d; vertices: jacket %d, shirt %d" % (bright[keep].sum(), keep.sum(), jacket.sum(), (~jacket).sum()))
print("face brightness percentiles 10/50/90:", np.percentile(fb[keep], [10, 50, 90]).round())
