"""face_moved2.py <face fbx> <face dump json> <tuck json> [body fbx]: visible face points (eyes, nose, mouth, cheeks, chin, lower forehead,
found from the face's own nose tip) moved per LOD by a tuck. Must be 0."""
import sys, os, json, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    ff, dj, tj = sys.argv[1:4]; bf = sys.argv[4] if len(sys.argv) > 4 else Library().files("Officials (O06)")["body"]
    body = worker.call("load_body", bf); fv, _ = worker.call("load_face", ff, body)
    m = (np.abs(fv[:, 0] - fv[:, 0].mean()) < 0.02); nose = fv[m][np.argmin(fv[m, 1])]
    D = json.load(open(dj)); T = json.load(open(tj)); out = []
    L0 = np.array(D["lods"][0]); P0 = np.c_[L0[:, 0], -L0[:, 1], L0[:, 2]] / 100
    off = nose - P0[np.argmin(np.where(np.abs(P0[:, 0] - P0[:, 0].mean()) < 0.02, P0[:, 1], 9))]       # dump (engine) -> fit space shift
    for lod in range(len(T["lods"])):
        L = np.array(D["lods"][lod]); P = np.c_[L[:, 0], -L[:, 1], L[:, 2]] / 100 + off; d = 100 * np.linalg.norm(np.array(T["lods"][lod]), axis=1)
        vis = (P[:, 1] < nose[1] + 0.06) & (P[:, 2] < nose[2] + 0.045) & (P[:, 2] > nose[2] - 0.085) & (np.abs(P[:, 0] - nose[0]) < 0.065)
        out.append("lod%d %d/%d" % (lod, (d[vis] > 0.1).sum(), vis.sum()))
    print(os.path.basename(tj), "visible face moved:", " | ".join(out))
