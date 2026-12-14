import sys, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
if __name__ == "__main__":
    W = "C:/Users/user/Documents/CharacterFix/work/mh_isa/"
    b = worker.call("load_body", W + "isa.fbx")
    names = ("Std_Skin_Head", "Std_Skin_Arm", "Material_001")
    sel = np.isin(b.mat, [b.material_names.index(n) for n in names])
    v = b.verts[np.unique(b.faces[sel])]; ue = np.c_[-v[:, 0], -v[:, 1], v[:, 2]] * 100.0
    np.savetxt(W + "body_skin_ue.txt", ue, fmt="%.3f")
    print("isa conform points", len(ue), "height %.1f cm" % np.ptp(ue[:, 2]))
