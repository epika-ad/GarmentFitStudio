import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
    f = worker.call("load_body", D + "SK_Fez_OldIsmail_Fit.fbx"); H = f.rest[f.bones.index("head")]
    Mi = np.linalg.inv(H); np.save(D + "fit_cur_local.npy", f.verts @ Mi[:3, :3].T + Mi[:3, 3]); print("head", np.round(H[:3, 3] * 100, 2))
