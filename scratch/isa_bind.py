import sys, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
if __name__ == "__main__":
    for who in ("isa", "luigj"):
        for f in ("mh_body.fbx", "%s.fbx" % who):
            b = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/mh_%s/%s" % (who, f)); bi = {n: i for i, n in enumerate(b.bones)}
            h = "hand_l" if "hand_l" in bi else "CC_Base_L_Hand"
            T = np.asarray(b.to_fit); M = b.bind_world.get(h)
            bw = (T @ M)[:3, 3] if M is not None else None
            print(who, f, "rest", b.rest[bi[h]][:3, 3].round(3), "bind", None if bw is None else np.round(bw, 3), "| mesh hand-region max x %.3f" % b.verts[:, 0].max())
