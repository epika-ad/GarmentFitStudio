# neck_visfix.py (16 Nov night; user: "a normal metahuman neck that doesnt look like a damn snake"): for each face in neckfix/faces.json,
# new neck moves = the old tuck moves kept only where the skin is under clothing (or within KEEP cm above the collar line, so it does not
# poke through when the head moves); every other neck point goes back exactly to the MetaHuman original (preNeckTuck backup).
# Characters with a beard: only the back half of the neck is restored (the beard groom is bound to the face there).
# Writes neckfix/<face>_moves.json (all LODs, engine local cm, for hl_visfix.py apply) and neckfix/<face>_cmp.png (before / after,
# rest pose on the body, with the clothing). Read only on Unreal assets.
import sys, os, json, numpy as np, cv2; sys.path.insert(0, ".")
import trimesh
from scipy.spatial import cKDTree
from garmentfit.render.render import Renderer, VIEWS
W = "C:/Users/user/Documents/CharacterFix/work/night"; N = W + "/neckfix"; DD = W + "/neckdump"
KEEP = float(os.environ.get("KEEP", "0.015"))
idx = json.load(open(DD + "/index.json")); users = json.load(open(N + "/face_users.json"))
people = {r["label"]: r for r in json.load(open(W + "/main_people.json"))}
only = sys.argv[1:]
TOFIT = lambda V: np.c_[-np.asarray(V)[:, 0], -np.asarray(V)[:, 1], np.asarray(V)[:, 2]] / 100.0
nz = lambda v: tuple(np.array(v) / np.linalg.norm(v)); VIEWS.update(nr=nz((1, 0, 0.05)), nl=nz((-1, 0, 0.05)), nq=nz((0.65, -0.75, 0.05)), nf=nz((0, -1, 0.05)), nb=nz((0, 1, 0.1)))
CT = np.zeros((4, 4, 3), np.uint8); CT[:] = (70, 90, 140)
Rn = Renderer((340, 380)); summary = {}
for fp, labs in users.items():
    name = fp.split("/")[-1]
    if only and name not in only and not any(l in only for l in labs): continue
    L = json.load(open("%s/%s_lods.json" % (N, name)))
    e = idx[labs[0]]; f = json.load(open("%s/%s.json" % (DD, e["face"]))); T = np.array(f["T"]); bones = f["bones"]
    VE = np.array(L["live"][0]); V0E = np.array(L["back"][0])
    if len(VE) != len(V0E) or len(VE) != len(f["V"]): print(name, "vertex counts differ, skipped"); continue
    cb = json.load(open("%s/%s.json" % (DD, e["cloth"][0]))).get("bones", {}) if e["cloth"] else {}
    chain = [b for b in ("spine_05", "neck_01", "neck_02", "head") if b in bones and b in cb]
    hz = np.array([bones[b][2] for b in chain]); dl = np.array([np.array(cb[b]) - np.array(bones[b]) for b in chain]) if len(chain) >= 2 else None
    warp = (lambda P: P + np.c_[[np.interp(P[:, 2], hz, dl[:, k]) for k in range(3)]].T) if dl is not None else (lambda P: P)
    B2 = {b: (cb[b] if b in cb else bones[b]) for b in bones}
    V = TOFIT(warp(VE)); V0 = TOFIT(warp(V0E))
    n1 = TOFIT([B2["neck_01"]])[0]; hd = TOFIT([B2["head"]])[0]; ax = (hd - n1) / np.linalg.norm(hd - n1)
    CL = []
    for k in e["cloth"]:
        c = json.load(open("%s/%s.json" % (DD, k))); CL.append((TOFIT(c["V"]), np.array(c["T"])))
    CV = np.vstack([c[0] for c in CL]); off = np.cumsum([0] + [len(c[0]) for c in CL[:-1]]); CTR = np.vstack([c[1] + o for c, o in zip(CL, off)])
    d = V0 - n1; t = d @ ax; q = d - np.outer(t, ax); r = np.linalg.norm(q, axis=1)
    e1 = np.cross(ax, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
    ang = np.degrees(np.arctan2(q @ e1, q @ e2))           # 0 = front (-Y), +-180 = back
    neck = (t > -0.03) & (t < np.linalg.norm(hd - n1) + 0.03) & (r < 0.09)
    neck &= ~((q[:, 1] < -0.03) & (t > 0.05))               # not the face / jaw front
    idn = np.where(neck)[0]
    tm = trimesh.Trimesh(CV, CTR, process=False)
    org = n1 + np.outer(t[idn], ax); dr = q[idn] / np.maximum(r[idn], 1e-9)[:, None]
    locs, ri, _ = tm.ray.intersects_location(org, dr, multiple_hits=True)
    hit = np.zeros(len(idn), bool)
    if len(ri): ok_ = np.linalg.norm(locs - org[ri], axis=1) < r[idn][ri] + 0.04; hit[ri[ok_]] = True
    covered = np.zeros(len(V), bool); covered[idn[hit]] = True
    # collar line per 15 degree sector = highest covered neck point there
    sec = ((ang + 180) // 15).astype(int) % 24; top = np.full(24, -np.inf)
    for s in range(24):
        m = covered & (sec == s)
        if m.any(): top[s] = t[m].max()
    above = t - top[sec]
    w = np.ones(len(V))                                      # 1 = keep the old tuck move, 0 = back to MetaHuman original
    vis = neck & ~covered
    w[vis] = np.clip(1 - above[vis] / KEEP, 0, 1)            # within KEEP above the collar line: fade out
    w[vis & ~np.isfinite(top[sec])] = 0.0                    # sectors without any clothing (open front): original
    band = neck & (t > 0.03) & (t < 0.07)                     # neck column radius (MetaHuman original); wider points = shoulder /
    rcol = np.percentile(r[band], 75) + 0.008 if band.sum() > 20 else 0.065   # trapezius skin that has to stay tucked under the clothes
    w[vis & (r > rcol)] = 1.0
    beard = any(people.get(l, {}) and any(c["n"] == "Beard" and c["v"] and c["a"] for c in people[l]["comps"]) for l in labs)
    if beard: w[neck & (np.abs(ang) < 100)] = np.maximum(w[neck & (np.abs(ang) < 100)], 1.0)   # front/sides under a beard: unchanged
    w[~neck] = 1.0
    mv_old = VE - V0E; new0 = mv_old * w[:, None]
    restored = neck & (w < 0.999) & (np.linalg.norm(mv_old, axis=1) > 0.05)
    # other LODs: weight of the nearest LOD0 vertex (backup positions)
    tree = cKDTree(V0E); lods = [new0.tolist()]
    for li in range(1, len(L["live"])):
        Ln, Bn = np.array(L["live"][li]), np.array(L["back"][li])
        if len(Ln) != len(Bn): lods.append((Ln - Bn).tolist()); continue
        _, j = tree.query(Bn); lods.append(((Ln - Bn) * w[j][:, None]).tolist())
    json.dump(dict(path=fp, backup=L["backup"], lods=lods), open("%s/%s_moves.json" % (N, name), "w"))
    summary[name] = dict(users=labs, beard=beard, restored_points=int(restored.sum()), restored_max_cm=round(float(np.linalg.norm(mv_old[restored], axis=1).max()) if restored.any() else 0, 2))
    # before / after picture
    Vn = TOFIT(warp(V0E + new0)); shots = []
    for lab2, VV in (("now", V), ("fixed", Vn)):
        Rn.clear_items()
        for c in CL: Rn.add(c[0], c[1], uv=np.full((len(c[1]), 3, 2), 0.5, np.float32), image=CT)
        Rn.add(VV, T)
        for v in ("nr", "nl", "nq", "nf", "nb"):
            s = Rn.shot(v, center=n1 + ax * 0.05, half_h=0.11).copy(); cv2.putText(s, "%s %s" % (lab2, v[1:]), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2); shots.append(s)
    img = cv2.cvtColor(np.vstack([np.hstack(shots[:5]), np.hstack(shots[5:])]), cv2.COLOR_RGB2BGR)
    bar = np.zeros((30, img.shape[1], 3), np.uint8); cv2.putText(bar, "%s (%s) | %d neck points back to MetaHuman original (up to %.1f cm)%s" % (name, ", ".join(labs), summary[name]["restored_points"], summary[name]["restored_max_cm"], " | beard: back half only" if beard else ""), (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    cv2.imwrite("%s/%s_cmp.png" % (N, name), np.vstack([bar, img])); print(name, summary[name])
old = json.load(open(N + "/summary.json")) if os.path.exists(N + "/summary.json") else {}
old.update(summary); json.dump(old, open(N + "/summary.json", "w"), indent=0)
