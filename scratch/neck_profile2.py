# neck_profile2.py <out.png> <C> <fitdir> <tucked face npy> (16 Nov night): crowd character's neck WITH its clothes in (a) the recorded
# standing idle and (b) the same idle with the head 2.5 cm lower on the neck (= A_StandingIdle_IsmailNew_NeckS25, what 37 characters play
# since 15 Nov), side / 3/4 / front. Question: does the shortened neck make the "snake" look?
import sys, json, numpy as np, cv2, glob; sys.path.insert(0, ".")
from scipy.spatial.transform import Rotation as Rot
from garmentfit.io.fbx_read import load_body, load_face
from garmentfit.core import qa, uepose
from garmentfit.core.weightrules import remap_to_body, _sparse
from garmentfit.render.render import Renderer, VIEWS
out, C, R, FN = sys.argv[1:5]
d = np.load(R + "/debug_fit.npz", allow_pickle=True); G, F, keep, uv, TI, TW = d["GR"], d["F"], d["keep"], d["uv"], d["TI"], d["TW"]
body = load_body(str(d["body_path"])); bix = {n: i for i, n in enumerate(body.bones)}
FF = __import__("os").environ.get("FACEF") or "input/newpeople/%s_face.fbx" % C; fb = load_body(FF); fv0, ff = load_face(FF, body); FWI, FWV = _sparse(remap_to_body(fb, body), 8)
fv = np.load(FN) if FN != "-" else fv0
tex = cv2.cvtColor(cv2.resize(cv2.imread(glob.glob(R + "/textures/*_D.png")[0]), (2048, 2048)), cv2.COLOR_BGR2RGB)
PF = __import__("os").environ.get("POSEF") or "output/pilot/idle_%s.json" % C; J = json.load(open(PF))
def m(t): M = np.eye(4); M[:3, :3] = Rot.from_quat(t[3:7]).as_matrix(); M[:3, 3] = t[:3]; return M
par = {n: J["ref_local"][n]["parent"] for n in J["ref_local"]}
def desc(root):
    out_ = []
    for n in J["play"]:
        p = n
        while p in par and p != root and par[p] != p: p = par[p]
        if p == root: out_.append(n)
    return out_
J2 = json.loads(json.dumps(J)); P = J2["play"]
n1 = np.array(P["neck_01"][:3]); hdp = np.array(P["head"][:3]); u = (hdp - n1) / np.linalg.norm(hdp - n1)
for n in desc("neck_02"):
    drop = 1.25 if n == "neck_02" else 2.5            # cm: neck_02 halfway, head and everything on it the full 2.5 cm
    P[n] = list(np.array(P[n][:3]) - u * drop) + list(P[n][3:])
json.dump(J2, open("output/pilot/_neckS25_tmp.json", "w"))
VIEWS.update(sr=tuple(np.array((1, 0, 0.05)) / np.linalg.norm((1, 0, 0.05))), sl=tuple(np.array((-1, 0, 0.05)) / np.linalg.norm((-1, 0, 0.05))),
             q3=tuple(np.array((0.65, -0.75, 0.05)) / np.linalg.norm((0.65, -0.75, 0.05))))
Rn = Renderer((400, 440)); rows = []
for lab, pf in (("idle (original neck length)", PF), ("idle with neck 2.5 cm shorter (in game now)", "output/pilot/_neckS25_tmp.json")):
    D = uepose.load(pf, body)[0]; Gq = qa.skin(D, G, TI, TW); Fq = qa.skin(D, fv, FWI, FWV)
    Rn.clear_items(); Rn.add(Gq, F[keep], uv=uv[keep], image=tex); Rn.add(Fq, ff)
    c = (D[bix["neck_01"]] @ body.rest[bix["neck_01"]])[:3, 3] + np.array([0, 0, 0.05])
    sh = []
    for v in ("sr", "sl", "q3", "front"):
        s = Rn.shot(v, center=c, half_h=0.12).copy(); sh.append(s)
    row = np.hstack(sh); cv2.putText(row, lab, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2); rows.append(row)
cv2.imwrite(out, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
