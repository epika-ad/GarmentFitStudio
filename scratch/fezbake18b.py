import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.io.fbx_write import write_skinned_garment
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
    f = worker.call("load_body", D + "SK_Fez_OldIsmail_Fit.fbx"); ob = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/oldslim/old_body.fbx")
    Ho = ob.rest[ob.bones.index("head")]; L = np.load(D + "fit5_local.npy")
    G = L @ Ho[:3, :3].T + Ho[:3, 3]
    hb = ob.bones.index("head"); WI = np.full((len(G), 1), hb, np.int32); WV = np.ones((len(G), 1), np.float32)
    uv = f.uv if f.uv is not None else np.zeros((len(f.faces), 3, 2), np.float32)
    write_skinned_garment(D + "SK_Fez_OldIsmail_Fit5.fbx", ob, G, f.faces, uv, f.mat, f.material_names, WI, WV, mesh_name="SK_Fez_OldIsmail_Fit")
    print("wrote Fit5")
