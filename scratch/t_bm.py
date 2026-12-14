import sys, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "tests")
from garmentfit.io import worker
from garmentfit.core import bodymask
from test_bodymask import _tube_around
if __name__ == "__main__":
    body = worker.call("load_body", "../GarmentFit/work/target_body.fbx")
    bix = {n: i for i, n in enumerate(body.bones)}
    z0 = body.rest[bix["pelvis"]][2, 3] + 0.05; z1 = body.rest[bix["spine_05"]][2, 3] - 0.02
    G, F, WI, WV = _tube_around(body, z0, z1)
    print("tube r", np.linalg.norm(G[:, :2] - G[:, :2].mean(0), axis=1).max(), "z", z0, z1, "faces", len(F))
    for m in (0.03, 0.0):
        hid, info = bodymask.hidden_faces(body, G, F, WI, WV, poses={}, margin=m, log=print)
    band = (body.verts[body.faces].mean(1)[:, 2] > z0) & (body.verts[body.faces].mean(1)[:, 2] < z1)
    print("band tris", band.sum())
