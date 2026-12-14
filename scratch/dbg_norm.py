import sys, numpy as np
sys.path.insert(0, ".")
import trimesh
from garmentfit.io import worker
from garmentfit.core import qa
if __name__ == "__main__":
    W = "C:/Users/user/Documents/CharacterFix/work/mh_luigj/"
    cc = worker.call("load_body", W + "luigj.fbx"); mh = worker.call("load_body", W + "mh_body.fbx")
    skin = ["Std_Skin_Head", "Std_Skin_Body", "Std_Skin_Arm", "Std_Skin_Leg"]
    skin_t = np.isin(cc.mat, [cc.material_names.index(n) for n in skin]); jac = cc.mat == cc.material_names.index("Jacket")
    NS = qa.mesh_normals(cc.verts, cc.faces[skin_t]); sv = np.unique(cc.faces[skin_t]); c = cc.verts[sv].mean(0)
    print("CC skin normals outward share %.2f" % np.mean(np.sum(NS[sv] * (cc.verts[sv] - c), 1) > 0))
    tm = trimesh.Trimesh(cc.verts, cc.faces[skin_t], process=False); jv = np.unique(cc.faces[jac])[::20]
    cp, d, tid = trimesh.proximity.closest_point(tm, cc.verts[jv]); n = NS[cc.faces[skin_t][tid][:, 0]]
    dn = np.sum((cc.verts[jv] - cp) * n, 1); print("jacket offset from skin: median %.1f mm, negative share %.2f, dist median %.1f mm" % (1000 * np.median(dn), np.mean(dn < 0), 1000 * np.median(d)))
    NM = qa.mesh_normals(mh.verts, mh.faces); cm = mh.verts.mean(0); print("MH normals outward share %.2f" % np.mean(np.sum(NM * (mh.verts - cm), 1) > 0))
