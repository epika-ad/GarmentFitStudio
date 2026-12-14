import numpy as np
D = "C:/Users/user/Documents/CharacterFix/work/oldslim/"
d = np.load(D + "faces.npz"); av, af, bv, bf, auv, buv = d["av"], d["af"], d["bv"], d["bf"], d["auv"], d["buv"]
uvd = np.abs(auv - buv).max(); print("uv corner max diff", uvd)
# old vertex -> new vertex through triangle corners
m = -np.ones(len(av), int); m[af.ravel()] = bf.ravel()
print("unmapped", (m < 0).sum())
B = bv[m]
# similarity align on the upper face (eyes, brow, nose): z between nose tip and brow on the front
z = av[:, 2]; front = av[:, 1] < np.percentile(av[:, 1], 50)  # MH faces look toward -Y?
print("y range", av[:, 1].min(), av[:, 1].max(), "x", av[:, 0].min(), av[:, 0].max(), "z", z.min(), z.max())
dd = np.abs(auv - buv).max(2).max(1)
print("triangles with matching uv: %.1f%%" % (100 * (dd < 1e-3).mean()))
am = np.load(D + "faces.npz")
import collections
print("first mismatch", np.where(dd >= 1e-3)[0][:10])
