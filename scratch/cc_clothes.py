import sys, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.io.fbx_write import write_skinned_garment
CLOTHES = {"luigj": ("TT_color", "FS_Shirt", "FS_Tie", "FS_waistcoat", "Jacket", "Material_001", "Material_002", "Material_003", "Material_004", "Material_005"),
           "isa": ("Material_001",)}
if __name__ == "__main__":
    for who, names in CLOTHES.items():
        W = "C:/Users/user/Documents/CharacterFix/work/mh_%s/" % who
        b = worker.call("load_body", W + "%s.fbx" % who)
        sel = np.isin(b.mat, [b.material_names.index(n) for n in names if n in b.material_names])
        F = b.faces[sel]; used = np.unique(F); remap = -np.ones(len(b.verts), int); remap[used] = np.arange(len(used))
        V = b.verts[used]; F2 = remap[F]
        mats_used = sorted(set(b.mat[sel])); mremap = {m: i for i, m in enumerate(mats_used)}
        M2 = np.array([mremap[m] for m in b.mat[sel]]); names2 = [b.material_names[m] for m in mats_used]
        write_skinned_garment(W + "%s_clothes.fbx" % who, b, V, F2, b.uv[sel], M2, names2, b.w_idx[used], b.w_val[used], mesh_name="SK_%s_Clothes" % who)
        print(who, "clothes", len(V), "verts", len(F2), "tris, materials", names2)
