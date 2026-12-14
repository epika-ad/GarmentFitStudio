import sys, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
if __name__ == "__main__":
    W = "C:/Users/user/Documents/CharacterFix/work/mh_luigj/"
    b = worker.call("load_body", W + "luigj.fbx")
    names = ("Std_Skin_Head", "Std_Skin_Body", "Std_Skin_Arm", "Std_Skin_Leg")
    sel = np.isin(b.mat, [b.material_names.index(n) for n in names])
    v = b.verts[np.unique(b.faces[sel])]; ue = np.c_[-v[:, 0], -v[:, 1], v[:, 2]] * 100.0
    np.savetxt(W + "body_skin_ue.txt", ue, fmt="%.3f")
    print("skin points", len(ue), "height %.1f cm" % np.ptp(ue[:, 2]), "arm span %.1f cm" % np.ptp(ue[:, 0]))
