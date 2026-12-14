import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    O = "C:/Users/user/Documents/CharacterFix/work/oldslim/"
    for tag, p in (("fez", "C:/Users/user/Documents/CharacterFix/work/night/fez18/new_fez.fbx"), ("newface", O + "new_face.fbx"), ("oldface", O + "old_face.fbx"), ("oldbody", O + "old_body.fbx")):
        b = worker.call("load_body", p)
        hi = b.bones.index("head") if "head" in b.bones else None
        print(tag, len(b.verts), "head", None if hi is None else np.round(b.rest[hi][:3, 3] * 100, 1), "zmax", round(b.verts[:, 2].max() * 100, 1), "nbones", len(b.bones), "facial", sum(1 for n in b.bones if n.startswith("FACIAL")), flush=True)
