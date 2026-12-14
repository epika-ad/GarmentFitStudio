# cross_refit.py <cross dump> <old outfit dump> <new outfit dump> <out moves json> <check png>: 14 Nov. The priest's chain + cross were
# made on the OLD cassock; the keep-shape cassock sits differently, so the chain floated like a halo. Every chain point keeps its own
# height above the cloth: nearest point on the old cassock -> nearest point on the new one + the same height along the new normal.
# The move is smoothed over SMOOTH cm (links keep their shape) and the pendant (largest piece) moves rigidly. Unreal cm, Z up.
import sys, os, json, numpy as np, trimesh
from scipy.spatial import cKDTree
SMOOTH = float(os.environ.get("SMOOTH", "1.5")); MINH = float(os.environ.get("MINH", "0.25"))
if __name__ == "__main__":
    CR, OLD, NEW = [json.load(open(p)) for p in sys.argv[1:4]]; outp, png = sys.argv[4], sys.argv[5]
    mk = lambda d: trimesh.Trimesh(np.array(d["lods"][0]["V"]), np.array(d["lods"][0]["T"]), process=False)
    old, new = mk(OLD), mk(NEW)
    def outn(m):   # 14 Nov: Geometry Script's triangle order gives INWARD normals for these meshes; orient them outward
        c = m.triangles_center; ax = np.array([np.median(m.vertices[:, 0]), np.median(m.vertices[:, 1])]); r = c[:, :2] - ax
        n = m.face_normals.copy(); return -n if ((n[:, :2] * r).sum(1) > 0).mean() < 0.5 else n
    NO, NN = outn(old), outn(new)
    X = np.array(CR["lods"][0]["V"]); T0 = np.array(CR["lods"][0]["T"])
    po, do, to = trimesh.proximity.closest_point(old, X)
    sgn = np.sign(((X - po) * NO[to]).sum(1)); h = np.maximum(sgn * do, MINH)
    pn, dn, tn = trimesh.proximity.closest_point(new, po)
    Xt = pn + NN[tn] * h[:, None]
    D = Xt - X
    # pieces: the pendant is the biggest connected piece (by bounding box), the chain is many small links
    cm = trimesh.Trimesh(X, T0, process=False); comps = trimesh.graph.connected_components(cm.edges, nodes=np.arange(len(X)))
    big = max(comps, key=lambda c: np.ptp(X[c], axis=0).max())
    tree = cKDTree(X); Ds = np.zeros_like(D)
    for i, nl in enumerate(tree.query_ball_point(X, SMOOTH)):
        nl = np.asarray(nl); w = np.exp(-2 * (np.linalg.norm(X[nl] - X[i], axis=1) / SMOOTH) ** 2); Ds[i] = (D[nl] * w[:, None]).sum(0) / w.sum()
    top = big[np.argsort(-X[big, 2])[:max(5, len(big) // 20)]]          # the pendant follows the chain where it hangs (its top loop)
    Ds[big] = Ds[top].mean(0)
    print("chain points %d, pendant %d (%s cm tall), move median %.2f cm, max %.2f cm, pendant move %s cm, old height median %.2f cm" % (
        len(X), len(big), round(float(np.ptp(X[big, 2])), 1), np.median(np.linalg.norm(Ds, axis=1)), np.linalg.norm(Ds, axis=1).max(), np.round(Ds[big][0], 2), np.median(h)))
    res = dict(path=CR["asset"], lods=[])
    for l in CR["lods"]:
        V = np.array(l["V"]); res["lods"].append(Ds[tree.query(V)[1]].tolist())
    json.dump(res, open(outp, "w"))
    # check picture: before (old cassock + chain) and after (new cassock + moved chain), front / side / back around the neck
    sys.path.insert(0, ".")
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    import cv2
    fit = lambda V: (V / 100.0) * np.array([1, -1, 1])   # Unreal cm -> fit metres (mirror y)
    shots = []
    for cloth, chain in ((old, X), (new, X + Ds)):
        R = get_renderer(); R.clear_items()
        R.add(fit(cloth.vertices), cloth.faces, uv=np.zeros((len(cloth.faces), 3, 2), np.float32), image=np.full((4, 4, 3), (60, 60, 70), np.uint8))
        R.add(fit(chain), T0, uv=np.zeros((len(T0), 3, 2), np.float32), image=np.full((4, 4, 3), (230, 230, 240), np.uint8))
        c = fit(X[big]).mean(0) + np.array([0, 0, 0.12])
        shots += [R.shot(v, center=c, half_h=0.22) for v in ("front", "side", "back")]
    cv2.imwrite(png, cv2.cvtColor(sheet(shots, label="top: old cassock + chain | bottom: new cassock + refitted chain"), cv2.COLOR_RGB2BGR))
