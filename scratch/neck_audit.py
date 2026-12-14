# neck_audit.py <dumpdir> <outdir> [labels...] (16 Nov night, read only): from hl_neck_dump.py output, per character
#  - neck skin points of the live face mesh between the collar base and the jaw; for each: moved vs the untucked preNeckTuck backup, and
#    visible (no clothing in its direction from the neck axis at its own height, or clothing only well inside the skin)
#  - metrics: visible points moved > 3 mm (count, max, mean), and the profile "waist" (how much narrower the visible neck gets than the
#    original at the narrowest height)
#  - a picture: original neck (backup) vs live neck, both with the upper-body clothing, right / left / 3/4 / front, rest pose
# -> <outdir>/<label>.png and <outdir>/audit.json
import sys, os, json, numpy as np, cv2; sys.path.insert(0, ".")
import trimesh
from garmentfit.render.render import Renderer, sheet, VIEWS
D, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
idx = json.load(open(D + "/index.json")); labs = sys.argv[3:] or sorted(idx)
cache = {}
def load(k):
    if k not in cache: cache[k] = json.load(open("%s/%s.json" % (D, k)))
    return cache[k]
TOFIT = lambda V: np.c_[-np.asarray(V)[:, 0], -np.asarray(V)[:, 1], np.asarray(V)[:, 2]] / 100.0   # engine cm (front +Y) -> m, front -Y
nz = lambda v: tuple(np.array(v) / np.linalg.norm(v))
VIEWS.update(nr=nz((1, 0, 0.05)), nl=nz((-1, 0, 0.05)), nq=nz((0.65, -0.75, 0.05)), nf=nz((0, -1, 0.05)))
CLOTHTEX = np.zeros((4, 4, 3), np.uint8); CLOTHTEX[:] = (70, 90, 140)
Rn = Renderer((380, 420)); res = json.load(open(O + "/audit.json")) if os.path.exists(O + "/audit.json") else {}
for lab in labs:
    e = idx.get(lab)
    if not e: continue
    try:
        f = load(e["face"]); T = np.array(f["T"]); bones = f.get("bones", {})
        if "neck_01" not in bones or "head" not in bones: print(lab, "no bones"); continue
        VE = np.array(f["V"]); V0E = np.array(load(e["backup"])["V"]) if e.get("backup") else VE.copy()
        if len(V0E) != len(VE): V0E = VE.copy()
        # in game the face follows the BODY skeleton (leader pose): move the face's spine_05 / neck / head regions onto the body's bones
        cb = load(e["cloth"][0]).get("bones", {}) if e["cloth"] else {}
        chain = [b for b in ("spine_05", "neck_01", "neck_02", "head") if b in bones and b in cb]
        if len(chain) >= 2:
            hz = np.array([bones[b][2] for b in chain]); dl = np.array([np.array(cb[b]) - np.array(bones[b]) for b in chain])
            def warp(P): return P + np.c_[[np.interp(P[:, 2], hz, dl[:, k]) for k in range(3)]].T
            VE, V0E = warp(VE), warp(V0E); bones = {b: (cb[b] if b in cb else bones[b]) for b in bones}
        V = TOFIT(VE); V0 = TOFIT(V0E)
        n1 = TOFIT([bones["neck_01"]])[0]; hd = TOFIT([bones["head"]])[0]; ax = (hd - n1) / np.linalg.norm(hd - n1)
        CL = [(TOFIT(load(k)["V"]), np.array(load(k)["T"])) for k in e["cloth"]]
        mv = np.linalg.norm(V - V0, axis=1)
        d = V0 - n1; t = d @ ax; q = d - np.outer(t, ax); r = np.linalg.norm(q, axis=1)
        neck = (t > -0.02) & (t < np.linalg.norm(hd - n1) + 0.02) & (r < 0.085) & (V0[:, 1] > n1[1] - 0.20)
        # exclude the face itself (jaw and in front of it): points in front of the neck above the jaw line
        jaw = (q[:, 1] < -0.03) & (t > 0.05)   # fit space front = -Y
        neck &= ~jaw
        idn = np.where(neck)[0]
        vis = np.ones(len(V), bool)
        if CL and len(idn):
            CV = np.vstack([c[0] for c in CL]); off = np.cumsum([0] + [len(c[0]) for c in CL[:-1]]); CT = np.vstack([c[1] + o for c, o in zip(CL, off)])
            tm = trimesh.Trimesh(CV, CT, process=False)
            org = n1 + np.outer(t[idn], ax); dr = q[idn] / np.maximum(r[idn], 1e-9)[:, None]
            locs, ri, _ = tm.ray.intersects_location(org, dr, multiple_hits=True)
            hit = np.zeros(len(idn), bool)
            if len(ri):
                dd_ = np.linalg.norm(locs - org[ri], axis=1); ok_ = dd_ < r[idn][ri] + 0.04
                hit[ri[ok_]] = True
            covered = hit   # any clothing in that direction (inside or outside the skin) = collar zone; no clothing = visible neck
            vis[idn[covered]] = False
        vn = neck & vis
        moved = vn & (mv > 0.003)
        # waist: per 1 cm height band, visible neck radius live vs original (median of the 25% largest radii = silhouette)
        dl = V - n1; tl = dl @ ax; rl = np.linalg.norm(dl - np.outer(tl, ax), axis=1); waist = 0.0
        for z in np.arange(0.0, np.linalg.norm(hd - n1), 0.01):
            b = vn & (np.abs(t - z) < 0.005)
            if b.sum() < 8: continue
            r0 = np.percentile(r[b], 75); r1 = np.percentile(rl[b], 75); waist = max(waist, r0 - r1)
        m = dict(visible_neck_points=int(vn.sum()), visible_moved=int(moved.sum()), visible_moved_max_mm=round(1000 * float(mv[moved].max()) if moved.any() else 0, 1),
                 visible_moved_mean_mm=round(1000 * float(mv[moved].mean()) if moved.any() else 0, 1), waist_mm=round(1000 * waist, 1),
                 tucked_total=int((mv > 0.001).sum()), has_backup=bool(e.get("backup")), face=e.get("face_path"))
        res[lab] = m
        shots = []
        for lab2, VV in (("original", V0), ("now", V)):
            Rn.clear_items()
            for c in CL: Rn.add(c[0], c[1], uv=np.full((len(c[1]), 3, 2), 0.5, np.float32), image=CLOTHTEX)
            Rn.add(VV, T)
            # moved visible points marked red on the live mesh
            for v in ("nr", "nl", "nq", "nf"):
                s = Rn.shot(v, center=n1 + ax * 0.05, half_h=0.11).copy(); cv2.putText(s, "%s %s" % (lab2, v[1:]), (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2); shots.append(s)
        img = np.vstack([np.hstack(shots[:4]), np.hstack(shots[4:])]); img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        bar = np.zeros((34, img.shape[1], 3), np.uint8); cv2.putText(bar, "%s | visible neck moved: %d pts, max %.0f mm | waist %.0f mm" % (lab, m["visible_moved"], m["visible_moved_max_mm"], m["waist_mm"]), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imwrite("%s/%s.png" % (O, lab), np.vstack([bar, img]))
        print(lab, m)
    except Exception as ex:
        print(lab, "ERROR", repr(ex)[:200])
json.dump(res, open(O + "/audit.json", "w"), indent=0)
