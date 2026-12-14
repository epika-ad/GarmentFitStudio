import sys, json, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
    f = worker.call("load_body", D + "SK_Fez_OldIsmail_Fit7.fbx")
    U = np.c_[f.verts[:, 0], -f.verts[:, 1], f.verts[:, 2]] * 100
    json.dump(U.tolist(), open(D + "fez_ue_ref.json", "w")); print(len(U))
