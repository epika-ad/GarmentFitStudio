"""fezfit18b.py: fit the new Ismail's fez to the old Ismail's real in-game head (exported 18 Nov 14:49).
Head-local frames; ICP similarity of the upper scalp; then check the brim gap and poke-through against the new Ismail's own fit."""
import sys, os, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from scipy.spatial import cKDTree
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
    fez = worker.call("load_body", D + "new_fez.fbx"); nf = worker.call("load_body", D + "new_face_game.fbx"); of = worker.call("load_body", D + "old_face_game.fbx")
    nb = worker.call("load_body", D + "new_body_game.fbx"); ob = worker.call("load_body", D + "old_body_game.fbx")
    H = lambda b: b.rest[b.bones.index("head")]
    for t, b in (("fez", fez), ("newface", nf), ("oldface", of), ("newbody", nb), ("oldbody", ob)):
        print(t, len(b.verts), "head cm", np.round(H(b)[:3, 3] * 100, 2), "zmax", round(b.verts[:, 2].max() * 100, 1), flush=True)
    def loc(M, P): Mi = np.linalg.inv(M); return P @ Mi[:3, :3].T + Mi[:3, 3]
    FZ = loc(H(fez), fez.verts); NH = loc(H(nf), nf.verts); OH = loc(H(of), of.verts)
    # head-local 'up' = model z of each head expressed in its head frame
    up_n = np.linalg.inv(H(nf))[:3, :3] @ np.array([0, 0, 1.0]); up_o = np.linalg.inv(H(of))[:3, :3] @ np.array([0, 0, 1.0])
    np.savez(D + "fezfit_local.npz", FZ=FZ, NH=NH, OH=OH, up_n=up_n, up_o=up_o, ff=fez.faces, nff=nf.faces, off=of.faces)
    print("up_n", np.round(up_n, 3), "up_o", np.round(up_o, 3))
