# neck_headfix.py (16 Nov night, user: "remove hats"): for each hat wearer's face (neckfix/faces.json), new moves = the old tuck moves
# with the HEAD part removed (everything higher than 5 cm below the head bone goes back to the MetaHuman original - that is where the hat
# tuck pressed the crown / sides in), the neck tuck below stays. Writes neckfix/hats/<face>_moves.json (all LODs) + _cmp.png (before /
# after head, front / side / back / top, no hat). Read only on Unreal assets.
import sys, os, json, numpy as np, cv2; sys.path.insert(0, ".")
from scipy.spatial import cKDTree
from garmentfit.render.render import Renderer, VIEWS
W = "C:/Users/user/Documents/CharacterFix/work/night"; N = W + "/neckfix"; O = N + "/hats"; DD = W + "/neckdump"
idx = json.load(open(DD + "/index.json")); byface = {e["face_path"]: e for e in idx.values()}
TOFIT = lambda V: np.c_[-np.asarray(V)[:, 0], -np.asarray(V)[:, 1], np.asarray(V)[:, 2]] / 100.0
nz = lambda v: tuple(np.array(v) / np.linalg.norm(v)); VIEWS.update(hf=nz((0, -1, 0.1)), hs=nz((1, 0, 0.1)), hb=nz((0, 1, 0.2)), ht=nz((0.3, -0.4, 1.0)))
Rn = Renderer((330, 360)); out = {}
for it in json.load(open(N + "/faces.json")):
    fp = it["face"]; name = fp.split("/")[-1]; e = byface.get(fp)
    if not e or not os.path.exists("%s/%s_lods.json" % (N, name)): print(name, "no data"); continue
    L = json.load(open("%s/%s_lods.json" % (N, name))); f = json.load(open("%s/%s.json" % (DD, e["face"]))); T = np.array(f["T"]); b = f["bones"]
    n1 = np.array(b["neck_01"]); hd = np.array(b["head"]); ax = (hd - n1) / np.linalg.norm(hd - n1); th = np.linalg.norm(hd - n1)   # cm
    def wgt(P):
        t = (np.asarray(P) - n1) @ ax; u = np.clip((t - (th - 5.0)) / 2.0, 0, 1); return 1 - u * u * (3 - 2 * u)   # 1 keep, 0 original
    lods = []; changed = 0
    for li in range(len(L["live"])):
        Ln, Bn = np.array(L["live"][li]), np.array(L["back"][li])
        if len(Ln) != len(Bn): lods.append((Ln - Bn).tolist()); continue
        w = wgt(Bn); mv = (Ln - Bn) * w[:, None]; lods.append(mv.tolist())
        if li == 0: changed = int(((np.linalg.norm(Ln - Bn, axis=1) > 0.05) & (w < 0.999)).sum()); mxr = float(np.linalg.norm((Ln - Bn)[w < 0.999], axis=1).max()) if (w < 0.999).any() else 0
    json.dump(dict(path=fp, backup=L["backup"], lods=lods), open("%s/%s_moves.json" % (O, name), "w"))
    V = TOFIT(np.array(L["live"][0])); Vn = TOFIT(np.array(L["back"][0]) + np.array(lods[0])); c = TOFIT([hd])[0] + np.array([0, 0, 0.03]); shots = []
    for lab, VV in (("now (hat tuck)", V), ("hat off", Vn)):
        Rn.clear_items(); Rn.add(VV, T)
        for v in ("hf", "hs", "hb", "ht"):
            s = Rn.shot(v, center=c, half_h=0.13).copy(); cv2.putText(s, lab, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2); shots.append(s)
    img = cv2.cvtColor(np.vstack([np.hstack(shots[:4]), np.hstack(shots[4:])]), cv2.COLOR_RGB2BGR)
    bar = np.zeros((28, img.shape[1], 3), np.uint8); cv2.putText(bar, "%s: %d head points back to original (up to %.1f cm)" % (name, changed, mxr), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    cv2.imwrite("%s/%s_cmp.png" % (O, name), np.vstack([bar, img])); out[name] = dict(changed=changed, max_cm=round(mxr, 2)); print(name, out[name])
json.dump(out, open(O + "/summary.json", "w"), indent=0)
