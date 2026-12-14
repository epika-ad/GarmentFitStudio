import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.io.fbx_write import write_skinned_garment
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
    f = worker.call("load_body", D + sys.argv[1]); ob = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/oldslim/old_body.fbx")
    H = f.rest[f.bones.index("head")]; L = np.load(D + sys.argv[2]); G = (L / 100) @ H[:3, :3].T + H[:3, 3]
    hb = ob.bones.index("head"); WI = np.full((len(G), 1), hb, np.int32); WV = np.ones((len(G), 1), np.float32)
    write_skinned_garment(D + sys.argv[3], ob, G, f.faces, f.uv, f.mat, f.material_names, WI, WV, mesh_name="SK_Fez_OldIsmail_Fit"); print("wrote", sys.argv[3])
