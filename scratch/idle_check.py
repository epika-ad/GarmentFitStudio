# idle_check.py <pose.json>...: does the standing idle lean the head and drop the shoulders? Compares the Play pose (component space)
# with the skeleton's reference pose: head and neck sideways from the middle of the collarbones, shoulder joints' height under the neck
import sys, json, numpy as np
from scipy.spatial.transform import Rotation as Rot
def m(t): M = np.eye(4); M[:3, :3] = Rot.from_quat(t[3:7]).as_matrix(); M[:3, 3] = t[:3]; return M
for p in sys.argv[1:]:
    J = json.load(open(p)); rl = J["ref_local"]; play = J["play"]; ref = {}
    def comp(n):
        if n not in ref:
            M = m(rl[n]["t"]); q = rl[n]["parent"]; ref[n] = (comp(q) @ M) if q in rl and q != n else M
        return ref[n]
    for n in rl: comp(n)
    out = []
    for lab, W in (("ref (neutral)", {n: ref[n][:3, 3] for n in ref}), ("idle (Play)", {n: m(play[n])[:3, 3] for n in play})):
        cl, cr = W["clavicle_l"], W["clavicle_r"]; mid = (cl + cr) / 2; side = (cl - cr) / np.linalg.norm(cl - cr)
        up = W["neck_01"] - W["spine_03"]; up -= side * (up @ side); up /= np.linalg.norm(up)
        lat = lambda n: (W[n] - mid) @ side
        hgt = lambda n: (W[n] - W["neck_01"]) @ up
        out.append("%s: sideways from collarbone middle (+ = his left): neck_01 %+.1f, neck_02 %+.1f, head %+.1f cm | shoulder joints below neck_01: L %.1f, R %.1f cm | clavicle tips L %.1f R %.1f cm" % (
            lab, lat("neck_01"), lat("neck_02"), lat("head"), -hgt("upperarm_l"), -hgt("upperarm_r"), -hgt("clavicle_l"), -hgt("clavicle_r")))
    print(p.split("/")[-1]); [print("   " + o) for o in out]
