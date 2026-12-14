import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
    for n in ("SK_Fez_OldIsmail_Fit3.fbx", "fez_in_ue.fbx", "old_body_game.fbx", "old_face_game.fbx", "new_fez.fbx", "new_face_game.fbx"):
        b = worker.call("load_body", D + n); H = b.rest[b.bones.index("head")]
        Mi = np.linalg.inv(H); L = (b.verts @ Mi[:3, :3].T + Mi[:3, 3]) * 100
        print(n, "head", np.round(H[:3, 3] * 100, 2), "z", np.round(b.verts[:, 2].min() * 100, 1), np.round(b.verts[:, 2].max() * 100, 1), "local x", np.round(L[:, 0].min(), 1), np.round(L[:, 0].max(), 1), flush=True)
