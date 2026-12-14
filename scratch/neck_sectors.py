import sys, os, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    f = Library().files("Officials (O06)"); body = worker.call("load_body", f["body"]); fv, ff = worker.call("load_face", f["face"], body)
    z = np.load(sys.argv[1]); G = z["GR"]; F = z["F"][z["keep"]]; used = np.zeros(len(G), bool); used[F.ravel()] = True
    bix = {n: i for i, n in enumerate(body.bones)}; n1 = body.rest[bix["neck_01"]][:3, 3]; hd = body.rest[bix["head"]][:3, 3]
    ax = (hd - n1) / np.linalg.norm(hd - n1)
    fwd = np.array([0, -1.0, 0])   # fit space front = -Y
    def cyl(P):
        d = P - n1; t = d @ ax; r = d - np.outer(t, ax); rr = np.linalg.norm(r, axis=1)
        side = np.cross(ax, fwd); a = np.degrees(np.arctan2(r @ side, r @ fwd)); return t, rr, a
    ts, rs, as_ = cyl(fv); tc, rc, ac = cyl(G[used])
    print("collar top (max t of cloth within 12 cm radius): %.1f cm" % (100 * tc[(rc < 0.12)].max()))
    for lo in range(-180, 180, 30):
        for th in (0.02, 0.04, 0.06):
            ms = (as_ >= lo) & (as_ < lo + 30) & (np.abs(ts - th) < 0.01) & (rs < 0.10)
            mc = (ac >= lo) & (ac < lo + 30) & (np.abs(tc - th) < 0.01) & (rc < 0.14)
            if ms.sum() < 3: continue
            skin = np.percentile(rs[ms], 90); inner = np.percentile(rc[mc], 5) if mc.sum() > 3 else np.nan; outer = np.percentile(rc[mc], 95) if mc.sum() > 3 else np.nan
            print("angle %4d..%4d  height %2d cm: skin r %.1f  cloth inner %.1f outer %.1f cm  -> %s" % (lo, lo + 30, th * 100, 100 * skin, 100 * inner, 100 * outer,
                  "NO CLOTH" if np.isnan(inner) else ("SKIN OUTSIDE by %.1f cm" % (100 * (skin - outer)) if skin > outer else ("skin through inner layer" if skin > inner else "ok"))))
