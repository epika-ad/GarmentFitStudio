import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
    ref = None
    for n in ("SK_Fez_OldIsmail_Fit5.fbx", "SK_Fez_OldIsmail_Fit6.fbx", "SK_Fez_OldIsmail_Fit7.fbx", "SK_Fez_OldIsmail_Fit9.fbx"):
        f = worker.call("load_body", D + n); H = f.rest[f.bones.index("head")]; Mi = np.linalg.inv(H); L = (f.verts @ Mi[:3, :3].T + Mi[:3, 3]) * 100
        c = L.mean(0)
        if ref is None: ref = L
        A, B = ref - ref.mean(0), L - c; U, S, Vt = np.linalg.svd(B.T @ A); R = U @ Vt
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        print("%s: centre (up %.1f, back %.1f, side %.1f) cm; rotation vs Fit5 %.1f deg; weights bone %s" % (n, c[0], c[1], c[2], ang, set(f.bones[i] for i in np.unique(f.w_idx[:, 0]))))
