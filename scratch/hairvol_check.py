# hairvol_check.py <dir>: rays from the head centre through every hair-hull point; a point pokes out if it lies beyond the outermost
# scarf hit on its ray (only rays that hit the scarf at all = the covered part, not the face opening or below the hem)
import sys, numpy as np, trimesh
D = sys.argv[1]; C = np.load(D + "/colliders.npz"); Z = np.load(D + "/scarf.npz")
m = trimesh.Trimesh(Z["V"], Z["F"], process=False); HV = C["HV"]
cen = np.array([HV[:, 0].mean(), HV[:, 1].mean(), HV[:, 2].min() + 0.6 * (HV[:, 2].max() - HV[:, 2].min())])
dirs = HV - cen; L = np.linalg.norm(dirs, axis=1); dirs /= L[:, None]
loc, ri, _ = m.ray.intersects_location(np.repeat(cen[None], len(HV), 0), dirs, multiple_hits=True)
far = np.zeros(len(HV))
for p, r in zip(loc, ri): far[r] = max(far[r], np.linalg.norm(p - cen))
hit = far > 0; out = hit & (L > far - 0.001)
print("hair points %d, covered %d, poking out %d, worst %.1f mm, mean gap %.1f mm" % (len(HV), hit.sum(), out.sum(), ((L - far)[out].max() * 1000 if out.any() else 0), ((far - L)[hit & ~out].mean() * 1000 if (hit & ~out).any() else 0)))
