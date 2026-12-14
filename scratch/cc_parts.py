import sys, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
if __name__ == "__main__":
    for who in ("luigj", "isa"):
        b = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/mh_%s/%s.fbx" % (who, who))
        bix = {n: i for i, n in enumerate(b.bones)}
        print(who, "verts", len(b.verts), "head joint z %.3f neck %.3f" % (b.rest[bix["CC_Base_Head"]][2, 3], b.rest[bix["CC_Base_NeckTwist01"]][2, 3]), "height %.3f" % np.ptp(b.verts[:, 2]))
        for k, n in enumerate(b.material_names):
            m = b.mat == k
            if m.sum() == 0: continue
            v = b.verts[np.unique(b.faces[m])]
            print("   %-24s tris %6d  z %.3f..%.3f  y %.3f..%.3f" % (n, m.sum(), v[:, 2].min(), v[:, 2].max(), v[:, 1].min(), v[:, 1].max()))
