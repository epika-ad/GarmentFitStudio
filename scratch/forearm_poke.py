import sys, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
from garmentfit.core import qa
if __name__ == "__main__":
    D = "C:/Users/user/Documents/CharacterFix/work/newism/full/"
    body = worker.call("load_body", D + "full_body.fbx"); bix = {n: i for i, n in enumerate(body.bones)}
    dom = np.array([body.bones[i] for i in body.w_idx[:, 0]])
    fore = np.array([d.startswith("lowerarm") for d in dom])
    for n in ("cl_IsmailQemali_Outfits_3", "cl_IsmailQemali_Outfits_5_Fixed"):
        c = worker.call("load_body", D + n + ".fbx"); remap = np.array([bix.get(b, 0) for b in c.bones])
        WI = remap[c.w_idx]
        for pn in ("rest", "arms_forward", "arms_up"):
            pose = {} if pn == "rest" else qa.POSES[pn]
            p_all = qa.poke(body, c.verts, WI, c.w_val, pose, fore)
            print("%s %-12s cloth points inside the forearm: %d of %d" % (n.replace("cl_IsmailQemali_", ""), pn, p_all, len(c.verts)))
