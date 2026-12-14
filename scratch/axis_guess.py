import sys, json, numpy as np, itertools; sys.path.insert(0, ".")
if __name__ == "__main__":
    from scipy.spatial import cKDTree
    from garmentfit.io import worker
    c = worker.call("load_body", "output/dom_cross/cross2.fbx"); L0 = np.array(json.load(open("output/dom_cross/cross_dump.json"))["lods"][0]) / 100
    qt = cKDTree(c.verts); best = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            X = L0[:, perm] * np.array(sg); X = X + (c.verts.mean(0) - X.mean(0))
            best.append((np.median(qt.query(X)[0]), perm, sg))
    best.sort(); print(best[:3])
