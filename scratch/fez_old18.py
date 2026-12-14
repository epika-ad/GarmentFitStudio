"""fez_old18.py: carry the new Ismail's fez onto the old Ismail rigidly: one similarity (rotation, uniform scale, move) that maps the new
skull onto the old skull (upper-head FACIAL joints + head joint), then a small lift/drop so it rests like on the new head.
Writes an FBX skinned 100% to the old body's head joint."""
import sys, os, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.io.fbx_write import write_skinned_garment
    O = "C:/Users/user/Documents/CharacterFix/work/oldslim/"; OUTF = "C:/Users/user/Documents/CharacterFix/work/night/fez18/SK_Fez_OldIsmail_Fit.fbx"
    fez = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/night/fez18/new_fez.fbx")
    nf = worker.call("load_body", O + "new_face.fbx"); of = worker.call("load_body", O + "old_face.fbx"); ob = worker.call("load_body", O + "old_body.fbx")
    hn = nf.rest[nf.bones.index("head")][:3, 3]; ho = of.rest[of.bones.index("head")][:3, 3]
    # landmarks: facial joints on the upper head (above the brow line) + the head joint itself
    names = [n for n in nf.bones if n.startswith("FACIAL") and n in of.bones and nf.rest[nf.bones.index(n)][2, 3] > hn[2] + 0.04]
    A = np.array([nf.rest[nf.bones.index(n)][:3, 3] for n in names] + [hn]); B = np.array([of.rest[of.bones.index(n)][:3, 3] for n in names] + [ho])
    ma, mb = A.mean(0), B.mean(0); a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (a ** 2).sum())
    res = np.linalg.norm((s * (R @ a.T)).T + mb - B, axis=1)
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    print("landmarks %d, scale %.4f, rotation %.1f deg, fit residual median %.1f mm max %.1f mm" % (len(names), s, ang, 1000 * np.median(res), 1000 * res.max()))
    T = lambda P: (s * (R @ (P - ma).T)).T + mb
    G = T(fez.verts)
    # how the fez rests on the new head: skull points inside the fez, measured as the crown clearance under the fez top
    def clearance(fv, Gv, h):
        top = Gv[:, 2].max(); inner = fv[np.linalg.norm(fv[:, :2] - Gv[:, :2].mean(0), axis=1) < 0.03]
        return top - inner[:, 2].max(), Gv[:, 2].min() - h[2]
    cn = clearance(nf.verts, fez.verts, hn); co = clearance(of.verts, G, ho)
    print("new: crown %.1f mm under the fez top, brim %.1f mm above the head joint" % (1000 * cn[0], 1000 * cn[1]))
    print("old (fitted): crown %.1f mm under the fez top, brim %.1f mm above the head joint" % (1000 * co[0], 1000 * co[1]))
    hb = ob.bones.index("head"); WI = np.full((len(G), 1), hb, np.int32); WV = np.ones((len(G), 1), np.float32)
    uv = fez.uv if fez.uv is not None else np.zeros((len(fez.faces), 3, 2), np.float32)
    write_skinned_garment(OUTF, ob, G, fez.faces, uv, fez.mat, fez.material_names, WI, WV, mesh_name="SK_Fez_OldIsmail_Fit")
    print("wrote", OUTF, "materials", fez.material_names)
