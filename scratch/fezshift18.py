import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
    f = worker.call("load_body", D + sys.argv[1]); H = f.rest[f.bones.index("head")]; Mi = np.linalg.inv(H); L = (f.verts @ Mi[:3, :3].T + Mi[:3, 3]) * 100
    sh = np.array([float(v) for v in sys.argv[2:5]]); np.save(D + "shift_try.npy", L + sh); print("shifted", sh)
