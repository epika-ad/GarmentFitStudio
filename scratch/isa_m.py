import sys, numpy as np
sys.path.insert(0, ".")
src = open("scratch/cc_to_mh_outfit.py").read().split('if __name__ == "__main__":')[0]
exec(src)
if __name__ == "__main__":
    W = "C:/Users/user/Documents/CharacterFix/work/mh_isa/"
    cc = worker.call("load_body", W + "isa.fbx"); mh = worker.call("load_body", W + "mh_body.fbx")
    cb = {n: i for i, n in enumerate(cc.bones)}; mb = {n: i for i, n in enumerate(mh.bones)}
    for a, b in (("CC_Base_L_Upperarm", "upperarm_l"), ("CC_Base_L_Forearm", "lowerarm_l"), ("CC_Base_L_Hand", "hand_l")):
        print(a, "CC", cc.rest[cb[a]][:3, 3].round(3), "MH", mh.rest[mb[b]][:3, 3].round(3))
    full = bone_maps(cc, mh)
    A, c0, c1 = full[cb["CC_Base_L_ForearmTwist01"]]
    print("forearm map rotation deg %.1f" % np.degrees(np.arccos(np.clip((np.trace(A / np.cbrt(abs(np.linalg.det(A)))) - 1) / 2, -1, 1))))
    sel = cc.mat == cc.material_names.index("Material_001"); v = np.unique(cc.faces[sel]); sl = v[cc.verts[v, 0] > 0.45][:3]
    print("sleeve pts", cc.verts[sl].round(3), "->", apply_maps(cc.verts[sl], cc.w_idx[sl], cc.w_val[sl], full).round(3))
