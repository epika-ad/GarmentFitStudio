import sys, numpy as np, collections
sys.path.insert(0, ".")
from garmentfit.io import worker
if __name__ == "__main__":
    cc = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/mh_isa/isa.fbx")
    sel = cc.mat == cc.material_names.index("Material_001"); v = np.unique(cc.faces[sel])
    sl = v[np.abs(cc.verts[v, 0]) > 0.35]
    print("sleeve-region points", len(sl), "dominant bones", collections.Counter(cc.bones[i] for i in cc.w_idx[sl, 0]).most_common(6))
    print("max weight on dominant: median %.2f" % np.median(cc.w_val[sl, 0]))
