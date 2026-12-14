import sys, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
if __name__ == "__main__":
    for who in ("luigj", "isa"):
        b = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/mh_%s/%s.fbx" % (who, who))
        k = b.material_names.index("Std_Skin_Head"); v = b.verts[np.unique(b.faces[b.mat == k])]
        ue = np.c_[-v[:, 0], -v[:, 1], v[:, 2]] * 100.0
        np.savetxt("C:/Users/user/Documents/CharacterFix/work/mh_%s/head_skin_ue.txt" % who, ue, fmt="%.3f")
        print(who, len(ue), "head skin points, UE z %.1f..%.1f, face side y %.1f..%.1f" % (ue[:, 2].min(), ue[:, 2].max(), ue[:, 1].min(), ue[:, 1].max()))
