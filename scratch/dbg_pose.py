import sys, numpy as np
sys.path.insert(0, ".")
sys.argv = ["x", "C:/Users/user/Documents/CharacterFix/work/mh_luigj/luigj.fbx", "C:/Users/user/Documents/CharacterFix/work/mh_luigj/mh_body.fbx", "o", "Std_Skin_Head,Std_Skin_Body,Std_Skin_Arm,Std_Skin_Leg", "x"]
from scipy.spatial import cKDTree
from garmentfit.io import worker
if __name__ == "__main__":
    cc = worker.call("load_body", sys.argv[1]); mh = worker.call("load_body", sys.argv[2])
    print("CC bbox", cc.verts.min(0).round(3), cc.verts.max(0).round(3)); print("MH bbox", mh.verts.min(0).round(3), mh.verts.max(0).round(3))
    cb = {n: i for i, n in enumerate(cc.bones)}; mb = {n: i for i, n in enumerate(mh.bones)}
    for a, b in (("CC_Base_Pelvis", "pelvis"), ("CC_Base_Head", "head"), ("CC_Base_L_Upperarm", "upperarm_l"), ("CC_Base_L_Hand", "hand_l"), ("CC_Base_L_Foot", "foot_l"), ("CC_Base_R_Hand", "hand_r")):
        print("%-20s CC %s  MH %s" % (a, cc.rest[cb[a]][:3, 3].round(3), mh.rest[mb[b]][:3, 3].round(3)))
