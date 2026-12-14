import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
    for n in ("old_face_game.fbx", "new_face_game.fbx"):
        f = worker.call("load_body", D + n); H = f.rest[f.bones.index("head")]; Mi = np.linalg.inv(H); L = (f.verts @ Mi[:3, :3].T + Mi[:3, 3]) * 100
        sc = L[:, 0] > 8
        tot = {}
        for i in np.where(sc)[0]:
            for b, w in zip(f.w_idx[i], f.w_val[i]):
                if w > 0: tot[f.bones[b]] = tot.get(f.bones[b], 0) + w
        s = sum(tot.values()); print(n, "scalp verts", sc.sum(), "weights:", sorted(((round(v / s, 3), k) for k, v in tot.items()), reverse=True)[:8])
