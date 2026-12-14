import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    f = Library().files("Officials (O06)"); body = worker.call("load_body", f["body"]); fv, ff = worker.call("load_face", f["face"], body)
    g = worker.call("load_garment", "input/scarves_1111/beige scarf/beige_scarf_3d_model.fbx")
    V = g.verts; print("scarf bbox", V.min(0).round(3), V.max(0).round(3), "verts", len(V), "tris", len(g.faces), "mats", g.material_names)
    print("face bbox", fv.min(0).round(3), fv.max(0).round(3))
    bix = {n: i for i, n in enumerate(body.bones)}; print("head joint", body.rest[bix["head"]][:3, 3].round(3), "neck_01", body.rest[bix["neck_01"]][:3, 3].round(3))
    # where is the face opening: the side of the scarf with the fewest points at mid height
    zc = V[:, 2].min() + 0.6 * np.ptp(V[:, 2]); band = V[np.abs(V[:, 2] - zc) < 0.05]; c = band[:, :2].mean(0)
    a = np.degrees(np.arctan2(band[:, 0] - c[0], -(band[:, 1] - c[1])))
    h, e = np.histogram(a, bins=12, range=(-180, 180)); print("points per 30deg sector at 60% height (0 = -Y front):", dict(zip(e[:-1].astype(int), h)))
