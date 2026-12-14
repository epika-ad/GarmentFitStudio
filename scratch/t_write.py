import sys, numpy as np, pickle
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.io.fbx_write import write_skinned_garment
if __name__ == "__main__":
    b = worker.call("load_body", "../GarmentFit/work/target_body.fbx")
    pickle.dump(b, open("scratch/body.pkl", "wb"))
    uv = np.zeros((len(b.faces), 3, 2), np.float32)
    write_skinned_garment("scratch/rt_body.fbx", b, b.verts, b.faces, uv, np.zeros(len(b.faces), int), ["M"], b.w_idx, b.w_val)
    r = worker.call("load_body", "scratch/rt_body.fbx")
    print("axes in/out", b.file_axes, r.file_axes, "unit", b.unit_meters, r.unit_meters)
    print("vert max diff (m)", np.abs(r.verts - b.verts).max(), "faces eq", np.array_equal(r.faces, b.faces))
    bi = {n: i for i, n in enumerate(r.bones)}
    print("bones", len(b.bones), len(r.bones), "joint diff", max(np.abs(r.rest[bi[n]][:3, 3] - b.rest[k][:3, 3]).max() for k, n in enumerate(b.bones) if n in bi))
    domb = np.array([b.bones[i] for i in b.w_idx[:, 0]]); domr = np.array([r.bones[i] for i in r.w_idx[:, 0]])
    print("dominant bone agreement", (domb == domr).mean(), "weight diff", np.abs(np.sort(r.w_val, 1) - np.sort(b.w_val, 1)).max())
    print("node count", len(b.nodes), len(r.nodes), "local diff", max(np.abs(x.local - y.local).max() for x, y in zip(b.nodes, r.nodes)))
