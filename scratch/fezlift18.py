import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.io.fbx_write import write_skinned_garment
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"; IN, OUTF, UP = sys.argv[1], sys.argv[2], float(sys.argv[3])
    f = worker.call("load_body", D + IN); ob = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/oldslim/old_body.fbx")
    Hf = f.rest[f.bones.index("head")]; G = f.verts + Hf[:3, 0] * (UP / 100)        # head-local x = up
    hb = ob.bones.index("head"); WI = np.full((len(G), 1), hb, np.int32); WV = np.ones((len(G), 1), np.float32)
    uv = f.uv if f.uv is not None else np.zeros((len(f.faces), 3, 2), np.float32)
    write_skinned_garment(D + OUTF, ob, G, f.faces, uv, f.mat, f.material_names, WI, WV, mesh_name="SK_Fez_OldIsmail_Fit"); print("wrote", OUTF, "up", UP, "dir", np.round(Hf[:3, 0], 3))
