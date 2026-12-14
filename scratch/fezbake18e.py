import sys, json, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.io.fbx_write import write_skinned_garment
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
    f = worker.call("load_body", D + "SK_Fez_OldIsmail_Fit7.fbx"); ob = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/oldslim/old_body.fbx")
    J = json.load(open(D + "user_xf.json")); Hc, Hm, T = (np.array(J[k]) for k in ("Hc", "Hmesh", "T"))
    U = np.c_[f.verts[:, 0], -f.verts[:, 1], f.verts[:, 2]] * 100; U4 = np.c_[U, np.ones(len(U))]
    A = np.linalg.inv(Hm) @ Hc @ T @ np.linalg.inv(Hc) @ Hm          # row-vector convention
    U2 = (U4 @ A)[:, :3]
    G = np.c_[U2[:, 0], -U2[:, 1], U2[:, 2]] / 100
    print("moved max %.2f cm, mean %.2f cm; size before %s after %s" % (100 * np.linalg.norm(G - f.verts, axis=1).max(), 100 * np.linalg.norm(G - f.verts, axis=1).mean(), np.round(np.ptp(f.verts, 0) * 100, 1), np.round(np.ptp(G, 0) * 100, 1)))
    hb = ob.bones.index("head"); WI = np.full((len(G), 1), hb, np.int32); WV = np.ones((len(G), 1), np.float32)
    uv = f.uv if f.uv is not None else np.zeros((len(f.faces), 3, 2), np.float32)
    write_skinned_garment(D + "SK_Fez_OldIsmail_Fit12.fbx", ob, G, f.faces, uv, f.mat, f.material_names, WI, WV, mesh_name="SK_Fez_OldIsmail_Fit")
    print("wrote Fit12")
