"""fezbake18.py: rigid placement only (tilt 7 deg front-down, 2 cm forward, x1.08, +0.1 cm) of the old Ismail's fez, in head space; no reshaping."""
import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.io.fbx_write import write_skinned_garment
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
    f = worker.call("load_body", D + "SK_Fez_OldIsmail_Fit.fbx"); ob = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/oldslim/old_body.fbx")
    Hf = f.rest[f.bones.index("head")]; Ho = ob.rest[ob.bones.index("head")]
    Mi = np.linalg.inv(Hf); L = (f.verts @ Mi[:3, :3].T + Mi[:3, 3]) * 100
    phi, s, dy, dx = 8.0, 1.12, -2.5, -3.25
    piv = L.mean(0); p = np.radians(phi); R = np.array([[np.cos(p), np.sin(p), 0], [-np.sin(p), np.cos(p), 0], [0, 0, 1]])
    L2 = ((L - piv) @ R.T * s + piv + np.array([dx, dy, 0])) / 100
    G = L2 @ Ho[:3, :3].T + Ho[:3, 3]
    hb = ob.bones.index("head"); WI = np.full((len(G), 1), hb, np.int32); WV = np.ones((len(G), 1), np.float32)
    uv = f.uv if f.uv is not None else np.zeros((len(f.faces), 3, 2), np.float32)
    write_skinned_garment(D + "SK_Fez_OldIsmail_Fit4.fbx", ob, G, f.faces, uv, f.mat, f.material_names, WI, WV, mesh_name="SK_Fez_OldIsmail_Fit")
    print("wrote Fit2, moved max %.1f cm" % (100 * np.linalg.norm(G - f.verts, axis=1).max()))
