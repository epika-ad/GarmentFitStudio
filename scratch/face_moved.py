"""face_moved.py <character> <tuck json>: visible face points moved per LOD (must be 0)."""
import sys, json, numpy as np; sys.path.insert(0, ".")
from garmentfit.io.fbx_read import load_body
C, T = sys.argv[1:3]; b = load_body("input/newpeople/%s_body.fbx" % C); hj = b.rest[b.bones.index("head")][:3, 3] * 100; out = []
for lod in range(3):
    L = np.array(json.load(open("input/newpeople/%s.json" % C))["lods"][lod]); M = np.array(json.load(open(T))["lods"][lod])
    P = np.c_[L[:, 0], -L[:, 1], L[:, 2]]; rel = P - (hj + [0, 0, 6]); d = np.linalg.norm(M, axis=1)
    face = (rel[:, 1] < -4) & (rel[:, 2] > -14) & (rel[:, 2] < 0) & (np.abs(rel[:, 0]) < 6); out.append("lod%d %d/%d" % (lod, (d[face] > 0.1).sum(), face.sum()))
print(C, "visible face moved:", " | ".join(out))
