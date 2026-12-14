import sys, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
if __name__ == "__main__":
    D = "C:/Users/user/Documents/CharacterFix/work/oldslim/"
    a = worker.call("load_body", D + "old_face.fbx"); b = worker.call("load_body", D + "new_face.fbx")
    print("old", a.verts.shape, a.faces.shape, a.mesh_name, "new", b.verts.shape, b.faces.shape, b.mesh_name)
    same = a.verts.shape == b.verts.shape and (a.faces == b.faces).all() if a.faces.shape == b.faces.shape else False
    print("same topology", same)
    np.savez(D + "faces.npz", av=a.verts, af=a.faces, bv=b.verts, bf=b.faces, auv=a.uv, buv=b.uv, am=a.mat, bm=b.mat, an=np.array(a.material_names), bn=np.array(b.material_names), aw=a.w_idx, ab=np.array(a.bones))
    bix = {n: i for i, n in enumerate(a.bones)}
    for nm in ("head", "FACIAL_C_FacialRoot", "FACIAL_C_Jaw", "neck_02"):
        if nm in bix: print(nm, a.rest[bix[nm]][:3, 3], b.rest[{n: i for i, n in enumerate(b.bones)}[nm]][:3, 3] if nm in b.bones else None)
