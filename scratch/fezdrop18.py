import sys, numpy as np; sys.path.insert(0, ".")
from scipy.spatial import cKDTree
if __name__ == "__main__":
    from garmentfit.io import worker
    D = "C:/Users/user/Documents/CharacterFix/work/night/fez18/"
    f = worker.call("load_body", D + sys.argv[1]); H = f.rest[f.bones.index("head")]; Mi = np.linalg.inv(H); L = (f.verts @ Mi[:3, :3].T + Mi[:3, 3]) * 100
    c = np.load(D + "fezclr.npz"); SV = c["OV"] + np.array([-1.5, 0, 0]); SN = c["ON"]; T = cKDTree(SV)
    bw = np.random.default_rng(0).dirichlet([1, 1, 1], size=(len(f.faces), 30)); P0 = np.einsum("fkj,fjc->fkc", bw, L[f.faces]).reshape(-1, 3)
    def mc(dx):
        P = P0 + [dx, 0, 0]; _, i = T.query(P); s = np.einsum("ij,ij->i", P - SV[i], SN[i]); return s
    for dx in np.arange(0, -6.01, -0.25):
        s = mc(dx); print("drop %.2f: min clearance %.2f, points inside skin %d" % (-dx, s.min(), (s < 0).sum()))
        if s.min() < -0.3: break
