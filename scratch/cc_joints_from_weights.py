"""Estimate Character Creator joint positions from the skin weights (where two neighbouring bone groups share a vertex about equally),
for CC models whose rig does not sit in the mesh (Isa Boletini: hands 14 cm off). Returns {cc bone: position (m)}.
Groups include the twist/share bones of a segment."""
import sys, numpy as np
sys.path.insert(0, ".")
from garmentfit.io import worker
SEG = {"Pelvis": ("CC_Base_Pelvis", "CC_Base_Hip"), "Waist": ("CC_Base_Waist",), "Spine01": ("CC_Base_Spine01",), "Spine02": ("CC_Base_Spine02", "CC_Base_R_Pectoral", "CC_Base_L_Pectoral"),
       "Neck": ("CC_Base_NeckTwist01", "CC_Base_NeckTwist02"), "Head": ("CC_Base_Head", "CC_Base_FacialBone", "CC_Base_JawRoot")}
for S in "LR":
    SEG.update({S + "Clav": ("CC_Base_%s_Clavicle" % S,), S + "Up": ("CC_Base_%s_Upperarm" % S, "CC_Base_%s_UpperarmTwist" % S), S + "Fore": ("CC_Base_%s_Forearm" % S, "CC_Base_%s_ForearmTwist" % S, "CC_Base_%s_Elbow" % S),
                S + "Hand": ("CC_Base_%s_Hand" % S,), S + "Thigh": ("CC_Base_%s_Thigh" % S, "CC_Base_%s_ThighTwist" % S), S + "Calf": ("CC_Base_%s_Calf" % S, "CC_Base_%s_CalfTwist" % S, "CC_Base_%s_Knee" % S),
                S + "Foot": ("CC_Base_%s_Foot" % S,), S + "Toe": ("CC_Base_%s_ToeBase" % S, "CC_Base_%s_Toe" % S)})
# joint (cc bone) = boundary between segment a (parent side) and segment b (child side)
JOINTS = {"CC_Base_NeckTwist01": ("Spine02", "Neck"), "CC_Base_Head": ("Neck", "Head"), "CC_Base_Waist": ("Pelvis", "Waist"), "CC_Base_Spine01": ("Waist", "Spine01"), "CC_Base_Spine02": ("Spine01", "Spine02")}
for S in "LR":
    JOINTS.update({"CC_Base_%s_Upperarm" % S: (S + "Clav", S + "Up"), "CC_Base_%s_Forearm" % S: (S + "Up", S + "Fore"), "CC_Base_%s_Hand" % S: (S + "Fore", S + "Hand"),
                   "CC_Base_%s_Calf" % S: (S + "Thigh", S + "Calf"), "CC_Base_%s_Foot" % S: (S + "Calf", S + "Foot"), "CC_Base_%s_ToeBase" % S: (S + "Foot", S + "Toe"), "CC_Base_%s_Thigh" % S: ("Pelvis", S + "Thigh")})
def estimate(b):
    names = b.bones; W = np.zeros((len(b.verts), len(SEG))); keys = list(SEG)
    for k, key in enumerate(keys):
        ids = [i for i, n in enumerate(names) if any(n.startswith(p) for p in SEG[key])]
        for c in range(b.w_idx.shape[1]):
            m = np.isin(b.w_idx[:, c], ids); W[m, k] += b.w_val[m, c]
    out = {}
    for j, (a, c) in JOINTS.items():
        wa, wc = W[:, keys.index(a)], W[:, keys.index(c)]; s = wa + wc
        m = (s > 0.8) & (np.minimum(wa, wc) > 0.25 * s)
        if m.sum() < 6: continue
        out[j] = (b.verts[m] * np.minimum(wa, wc)[m, None]).sum(0) / np.minimum(wa, wc)[m].sum()
    return out
if __name__ == "__main__":
    b = worker.call("load_body", sys.argv[1]); est = estimate(b)
    for j in sorted(est):
        r = b.rest[b.bones.index(j)][:3, 3] if j in b.bones else None
        print("%-22s est %s  rig %s  diff %.1f cm" % (j, np.round(est[j] * 100, 1), np.round(r * 100, 1) if r is not None else None, 100 * np.linalg.norm(est[j] - r) if r is not None else -1))
