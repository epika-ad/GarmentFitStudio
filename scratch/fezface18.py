"""Shift the fez in head space by the face-head offset at frame -79 so that, following the Face's head bone, it renders exactly where it is now."""
import sys, json, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.io.fbx_write import write_skinned_garment
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
    f = worker.call("load_body", D + "SK_Fez_OldIsmail_Fit12.fbx"); ob = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/oldslim/old_body.fbx")
    Hm = np.array(json.load(open(D + "user_xf.json"))["Hmesh"])          # UE row-vector matrix of the head ref
    dl = -np.array([float(v) for v in sys.argv[1:4]])                    # undo the face-head offset (UE head-bone axes)
    dc = dl @ Hm[:3, :3]                                                  # into UE component space
    U = np.c_[f.verts[:, 0], -f.verts[:, 1], f.verts[:, 2]] * 100 + dc
    G = np.c_[U[:, 0], -U[:, 1], U[:, 2]] / 100
    hb = ob.bones.index("head"); WI = np.full((len(G), 1), hb, np.int32); WV = np.ones((len(G), 1), np.float32)
    write_skinned_garment(D + "SK_Fez_OldIsmail_Fit13.fbx", ob, G, f.faces, f.uv, f.mat, f.material_names, WI, WV, mesh_name="SK_Fez_OldIsmail_Fit")
    print("shift comp", np.round(dc, 2), "wrote Fit13")
