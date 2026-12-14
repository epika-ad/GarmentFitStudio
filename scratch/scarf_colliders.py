"""Collider meshes (fit space, metres) for draping a headscarf in Blender: head (MetaHuman face mesh), shoulders/torso (body above the chest),
hair volume (convex hull of the hair points per height band, slightly inflated). usage: scarf_colliders.py <body.fbx> <face.fbx> <hair_fitspace.npy> <out.npz>"""
import sys, numpy as np
sys.path.insert(0, ".")
from scipy.spatial import ConvexHull
from garmentfit.io import worker
if __name__ == "__main__":
    body_p, face_p, hair_p, out = sys.argv[1:5]
    body = worker.call("load_body", body_p); FV, FT = worker.call("load_face", face_p, body)
    bi = {n: i for i, n in enumerate(body.bones)}; sh = body.rest[bi["clavicle_l"]][2, 3]
    keep = body.verts[:, 2] > sh - 0.22; idx = -np.ones(len(body.verts), int); idx[keep] = np.arange(keep.sum())
    BT = body.faces[keep[body.faces].all(1)]; BV = body.verts[keep]; BT = idx[BT]
    H = np.load(hair_p); hc = np.array([H[:, 0].mean(), H[:, 1].mean(), 0])
    H = H[H[:, 1] > np.asarray(FV)[:, 1].min() + 0.05]          # hair behind the face plane only (the hull must not cover the face)
    hull = ConvexHull(H); HV = H[hull.vertices]; remap = {v: i for i, v in enumerate(hull.vertices)}; HT = np.array([[remap[a] for a in s] for s in hull.simplices])
    np.savez(out, FV=np.asarray(FV), FT=np.asarray(FT), BV=BV, BT=BT, HV=HV, HT=HT, top=FV[:, 2].max())
    print("face %d verts, body %d, hair hull %d; head top %.3f m; hair z %.3f..%.3f" % (len(FV), len(BV), len(HV), FV[:, 2].max(), H[:, 2].min(), H[:, 2].max()))
