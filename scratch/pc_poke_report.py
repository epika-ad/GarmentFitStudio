"""Before any push: which MetaHuman body regions stick out through a bone-only mapped CC outfit, and how deep (mm).
usage: pc_poke_report.py <cc.fbx> <mh_body.fbx> <cloth materials,...>"""
import sys, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scratch")
import trimesh
from scipy.spatial import cKDTree
from garmentfit.io import worker
from garmentfit.core import qa
from cc_to_mh_outfit import bone_maps, apply_maps
if __name__ == "__main__":
    cc = worker.call("load_body", sys.argv[1]); mh = worker.call("load_body", sys.argv[2]); cm = sys.argv[3].split(",")
    mapped = apply_maps(cc.verts, cc.w_idx, cc.w_val, bone_maps(cc, mh))
    ct = np.isin(cc.mat, [cc.material_names.index(n) for n in cm if n in cc.material_names])
    used = np.unique(cc.faces[ct]); C = mapped[used]
    tmB = trimesh.Trimesh(mh.verts, mh.faces, process=False)
    inside = tmB.contains(C) if tmB.is_watertight else None
    N = qa.mesh_normals(mh.verts, mh.faces); c0 = mh.verts.mean(0); N = np.where(((mh.verts - c0) * N).sum(1)[:, None] < 0, -N, N)
    d, j = cKDTree(mh.verts).query(C); depth = ((mh.verts[j] - C) * N[j]).sum(1)  # >0: cloth point under the skin surface
    poke = depth > 0.001
    dom = np.array([mh.bones[i] for i in mh.w_idx[j, 0]])
    groups = {"neck": ("neck", "head"), "shoulder": ("clavicle",), "chest": ("spine_04", "spine_05"), "belly": ("spine_01", "spine_02", "spine_03"), "hips": ("pelvis",),
              "upperarm": ("upperarm",), "forearm": ("lowerarm", "hand"), "thigh": ("thigh",), "calf": ("calf",), "foot": ("foot", "ball")}
    print("cloth points %d, under the skin %d" % (len(C), poke.sum()))
    for k, keys in groups.items():
        m = np.array([any(dd.startswith(x) for x in keys) for dd in dom]) & poke
        if m.sum(): print("  %-9s %5d points, depth median %4.1f mm, 95%% %4.1f mm" % (k, m.sum(), 1000 * np.median(depth[m]), 1000 * np.percentile(depth[m], 95)))
