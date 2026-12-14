import sys, numpy as np
sys.path.insert(0, ".")
import trimesh
from garmentfit.io import worker
if __name__ == "__main__":
    for tag, f in (("original", "C:/Users/user/Documents/CharacterFix/work/mh_luigj/luigj.fbx"), ("transferred", "C:/Users/user/Documents/CharacterFix/work/mh_luigj/luigj_outfit_exact.fbx")):
        g = worker.call("load_body", f)
        z0 = g.verts[:, 2].max()
        names = g.material_names; out = []
        for zf in (0.80, 0.77, 0.74, 0.71):
            z = zf * 1.82 - (0.06 if tag == "transferred" else 0.0)
            org = np.array([[0.0, -1.0, z]]); tm = trimesh.Trimesh(g.verts, g.faces, process=False)
            loc, ri, ti = tm.ray.intersects_location(org, np.array([[0, 1.0, 0]]), multiple_hits=False)
            out.append("z %.2f -> %s" % (z, names[g.mat[ti[0]]] if len(ti) else "-"))
        print(tag, "| front-centre first hit:", "; ".join(out))
