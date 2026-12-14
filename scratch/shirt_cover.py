# shirt_cover.py <shirt dump json> <coat dump json> <out del json> [png]: 14 Nov. Which shirt triangles lie fully under the coat?
# A shirt point is covered when 5 rays (its outward normal and 4 tilts of TILT degrees) all hit the coat within RMAX cm. A triangle
# goes only if all 3 corners are covered. Never within WRIST cm of a hand bone (cuffs) or above the neck. Units: Unreal cm, Z up.
import sys, json, os, numpy as np, trimesh
RMAX = float(os.environ.get("RMAX", "6")); TILT = float(os.environ.get("TILT", "28")); WRIST = float(os.environ.get("WRIST", "14"))
if __name__ == "__main__":
    S = json.load(open(sys.argv[1])); C = json.load(open(sys.argv[2])); outp = sys.argv[3]
    cl = C["lods"][0]; coat = trimesh.Trimesh(np.array(cl["V"]), np.array(cl["T"]), process=False)
    B = S.get("bones") or C.get("bones") or {}
    hands = [np.array(B[k]) for k in ("hand_l", "hand_r") if k in B]; neck = np.array(B["neck_01"]) if "neck_01" in B else None
    res = dict(lods=[], stats=[])
    for li, l in enumerate(S["lods"]):
        V = np.array(l["V"]); T = np.array(l["T"]); good = (T >= 0).all(1)
        m = trimesh.Trimesh(V, T[good], process=False); N = np.zeros_like(V)
        fn = m.face_normals * m.area_faces[:, None]
        for k in range(3): np.add.at(N, T[good][:, k], fn)
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
        # outward check: from the body axis (x=0 at the torso; the arm bone line for sleeves is approximated by the radial check too)
        cen = V.mean(0); rad = V - np.array([cen[0], cen[1], V[:, 2].mean()]); rad[:, 2] = 0
        flip = (N * rad).sum(1) < 0
        if os.environ.get("AUTOFLIP"): N[flip] *= -1        # 14 Nov: Unreal dumps give inward normals for most points
        a = np.radians(TILT); up = np.array([0, 0, 1.0])
        side = np.cross(N, up); side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9; up2 = np.cross(side, N)
        dirs = [N, N * np.cos(a) + side * np.sin(a), N * np.cos(a) - side * np.sin(a), N * np.cos(a) + up2 * np.sin(a), N * np.cos(a) - up2 * np.sin(a)]
        BO = float(os.environ.get("BACKOFF", "0"))          # 14 Nov (old Ismail): shirt already 0-2 cm OUTSIDE the coat at the back seams
        cov = np.ones(len(V), bool); cov_b = np.ones(len(V), bool)
        for d in dirs:
            if BO > 0:                                       # same 5 rays, started BO cm inside the shirt
                ob = V - d * BO; lb, rb, _ = coat.ray.intersects_location(ob, d, multiple_hits=False)
                hb = np.full(len(V), np.inf)
                if len(rb): np.minimum.at(hb, rb, np.linalg.norm(lb - ob[rb], axis=1))
                cov_b &= hb < RMAX + BO
            org = V + d * 0.05
            locs, ri, _ = coat.ray.intersects_location(org, d, multiple_hits=False)
            hit = np.full(len(V), np.inf)
            if len(ri): np.minimum.at(hit, ri, np.linalg.norm(locs - org[ri], axis=1))
            cov &= hit < RMAX
        if BO > 0: cov |= cov_b & (N[:, 1] < 0.3)           # never on the front (+Y), where the shirt shows between the lapels
        for h in hands: cov &= np.linalg.norm(V - h, axis=1) > WRIST
        if neck is not None: cov &= V[:, 2] < neck[2] + float(os.environ.get("NECK_ABOVE", "0"))
        tri = np.where(good & cov[np.where(T < 0, 0, T)].all(1))[0]
        res["lods"].append(tri.tolist()); res["stats"].append("lod %d: %d of %d shirt points covered, %d of %d triangles to hide (%d normals flipped)" % (li, cov.sum(), len(V), len(tri), good.sum(), flip.sum()))
        print(res["stats"][-1])
    json.dump(res, open(outp, "w"))
    if len(sys.argv) > 4:   # check picture: kept shirt (white), hidden shirt (red), coat (dark, see-through look from 4 sides)
        sys.path.insert(0, "."); from garmentfit.pipeline import get_renderer
        from garmentfit.render.render import sheet
        import cv2
        l = S["lods"][0]; V = np.array(l["V"]) / 100.0; T = np.array(l["T"]); V = V[:, [0, 1, 2]] * np.array([1, -1, 1])   # UE -> fit (mirror y)
        hid = np.zeros(len(T), bool); hid[res["lods"][0]] = True
        R = get_renderer(); R.clear_items()
        for msk, col in ((~hid, (235, 235, 235)), (hid, (220, 40, 40))):
            if msk.any(): R.add(V, T[msk], uv=np.zeros((msk.sum(), 3, 2), np.float32), image=np.full((4, 4, 3), col, np.uint8))
        shots = [R.shot(v) for v in ("front", "side", "back", "threequarter")]
        cv2.imwrite(sys.argv[4], cv2.cvtColor(sheet(shots, label="shirt: red = hidden under the coat"), cv2.COLOR_RGB2BGR))
