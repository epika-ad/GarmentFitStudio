import sys, numpy as np
sys.path.insert(0, ".")
from scipy.spatial import cKDTree
from garmentfit.io import worker
if __name__ == "__main__":
    D = "C:/Users/user/Documents/CharacterFix/work/newism/full/"
    a = worker.call("load_body", D + "full_body.fbx"); b = worker.call("load_body", D + "trim_body.fbx")
    print("full", a.verts.shape, a.faces.shape, "trim", b.verts.shape, b.faces.shape)
    d, j = cKDTree(a.verts).query(b.verts); print("trim verts found in full: median %.3f mm, max %.3f mm" % (1000 * np.median(d), 1000 * d.max()))
    bi = {n: i for i, n in enumerate(a.bones)}; bj = {n: i for i, n in enumerate(b.bones)}
    print("hand_r joint diff mm", 1000 * np.abs(a.rest[bi["hand_r"]][:3, 3] - b.rest[bj["hand_r"]][:3, 3]).max())
