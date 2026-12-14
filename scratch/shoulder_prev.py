# shoulder_prev.py <out.png> <raise_cm_L> <raise_cm_R>: crowd 04 (body + jacket fit + face) in the recorded standing idle, as is and with the
# collarbones rotated up so the shoulder joints rise by the given cm (arm chain follows), front view, side by side. Offline preview only.
import sys, json, glob, numpy as np, cv2; sys.path.insert(0, ".")
from scipy.spatial.transform import Rotation as Rot
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.core import qa, uepose
from garmentfit.core.weightrules import remap_to_body, _sparse
from garmentfit.render.render import Renderer, sheet, VIEWS
out, rl_, rr_ = sys.argv[1], float(sys.argv[2]) / 100, float(sys.argv[3]) / 100
C = "N_Malo_51"; R = "output/newpeople/%s_TripoHug3" % C; PF = "output/pilot/idle_%s.json" % C
d = np.load(R + "/debug_fit.npz", allow_pickle=True); G, F, keep, uv, TI, TW = d["GR"], d["F"], d["keep"], d["uv"], d["TI"], d["TW"]
body = load_body(str(d["body_path"])); bix = {n: i for i, n in enumerate(body.bones)}
fb = load_body("input/newpeople/%s_face.fbx" % C); fv, ff = load_face("input/newpeople/%s_face.fbx" % C, body); fv = np.load("output/newpeople/N_Malo_51_h3_back70.npy"); FWI, FWV = _sparse(remap_to_body(fb, body), 8)
tex = cv2.cvtColor(cv2.resize(cv2.imread(glob.glob(R + "/textures/*_D.png")[0]), (2048, 2048)), cv2.COLOR_BGR2RGB)
J = json.load(open(PF)); play = J["play"]
def m(t): M = np.eye(4); M[:3, :3] = Rot.from_quat(t[3:7]).as_matrix(); M[:3, 3] = t[:3]; return M
def raised(dl, dr):
    P = {n: m(v) for n, v in play.items()}
    par = {n: J["ref_local"][n]["parent"] for n in J["ref_local"]}
    def desc(root): return [n for n in P if any(a == root for a in anc(n))] + [root]
    def anc(n):
        out_ = []; 
        while n in par and par[n] in P and par[n] != n: n = par[n]; out_.append(n)
        return out_
    for s, dz in (("l", dl), ("r", dr)):
        if dz == 0: continue
        c = P["clavicle_" + s][:3, 3]; u = P["upperarm_" + s][:3, 3]; L = np.linalg.norm(u - c)
        up = P["neck_01"][:3, 3] - P["spine_03"][:3, 3]; up /= np.linalg.norm(up)
        v = (u - c) / L; ax = np.cross(v, up); ax /= np.linalg.norm(ax)
        th = np.arcsin(np.clip(dz * 100 / L, -1, 1))   # play is in cm
        Rm = np.eye(4); Rm[:3, :3] = Rot.from_rotvec(ax * th).as_matrix(); T1 = np.eye(4); T1[:3, 3] = -c; T2 = np.eye(4); T2[:3, 3] = c
        for n in desc("clavicle_" + s):
            if n != "clavicle_" + s or True: P[n] = T2 @ Rm @ T1 @ P[n]
    J2 = dict(J); J2["play"] = {n: list(M[:3, 3]) + list(Rot.from_matrix(M[:3, :3]).as_quat()) for n, M in P.items()}
    json.dump(J2, open("output/pilot/_shoulder_tmp.json", "w")); return uepose.load("output/pilot/_shoulder_tmp.json", body)[0]
shots = []; Rn = Renderer((560, 700))
for lab, D in (("idle now", uepose.load(PF, body)[0]), ("shoulders up L %.1f, R %.1f cm" % (100 * rl_, 100 * rr_), raised(rl_, rr_))):
    Bq = qa.skin(D, body.verts, body.w_idx, body.w_val); Gq = qa.skin(D, G, TI, TW); Fq = qa.skin(D, fv, FWI, FWV)
    hidden = None
    Rn.clear_items(); Rn.add(Gq, F[keep], uv=uv[keep], image=tex); Rn.add(Fq, ff)
    n1 = (D[bix["neck_01"]] @ body.rest[bix["neck_01"]])[:3, 3]
    s = Rn.shot("front", center=n1 + np.array([0, 0, -0.16]), half_h=0.36); s = s.copy(); cv2.putText(s, lab, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    for sd in "lr":
        z = (D[bix["upperarm_" + sd]] @ body.rest[bix["upperarm_" + sd]])[2, 3]
    shots.append(s)
cv2.imwrite(out, cv2.cvtColor(np.hstack(shots), cv2.COLOR_RGB2BGR))
