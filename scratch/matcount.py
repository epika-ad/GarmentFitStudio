import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    for f in sys.argv[1:]:
        g = worker.call("load_garment", f); print(f.split("/")[-1], {n: int((g.mat == i).sum()) for i, n in enumerate(g.material_names)}, "uv range", g.uv.reshape(-1, 2).min(0).round(2), g.uv.reshape(-1, 2).max(0).round(2))
