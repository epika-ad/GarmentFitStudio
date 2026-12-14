# neck_shorten.py <face json> <body bones json> <out moves json> [tuck moves json] (15 Nov, user: "some necks are way too long"):
# shorter visible neck = the head slides down DELTA cm on the FACE mesh (positions only, every LOD), fading linearly from 0 just above
# the neck base (neck_01 + LOWOFF) to the full DELTA at the skull base (head - TOPOFF) and above; the neck seam with the body never moves.
# The neck tuck already applied to this face is added on top (apply_face_moves restores the untouched backup first). Unreal cm, Z up.
import sys, json, os, numpy as np
DELTA = float(os.environ.get("DELTA", "1.5")); LOWOFF = float(os.environ.get("LOWOFF", "2.0")); TOPOFF = float(os.environ.get("TOPOFF", "1.0"))
if __name__ == "__main__":
    F = json.load(open(sys.argv[1])); outp = sys.argv[3]
    T = json.load(open(sys.argv[4])) if len(sys.argv) > 4 and sys.argv[4] != "-" else None
    # 15 Nov: face meshes live in their OWN space (not the body's), so the neck comes from the face itself: seam = lowest point,
    # chin = first front-centre point above the biggest height gap over the front of the neck
    V0 = np.array(F["lods"][0] if isinstance(F["lods"][0][0], list) else F["lods"][0]["V"], float); zmin = V0[:, 2].min()
    fr = np.sort(V0[(np.abs(V0[:, 0]) < 2.0) & (V0[:, 1] > np.median(V0[:, 1]) + 2.0) & (V0[:, 2] < zmin + 25), 2])
    if len(fr) > 1 and np.diff(fr).max() > 4: chin = fr[np.argmax(np.diff(fr)) + 1]
    else: chin = fr[0] if len(fr) else zmin + 0.35 * (V0[:, 2].max() - zmin)
    z0 = zmin + LOWOFF; z1 = chin - TOPOFF
    res = dict(path=F["path"], lods=[]); st = []
    for li, lod in enumerate(F["lods"]):
        V = np.array(lod if isinstance(lod[0], list) else lod["V"], float)
        w = np.clip((V[:, 2] - z0) / max(z1 - z0, 1.0), 0, 1)
        mv = np.zeros_like(V); mv[:, 2] = -DELTA * w
        if T is not None:
            tm = np.array(T["lods"][li], float)
            if tm.shape != mv.shape: raise SystemExit("tuck moves do not match LOD %d (%s vs %s)" % (li, tm.shape, mv.shape))
            mv += tm
        res["lods"].append(mv.round(4).tolist()); st.append("lod%d %d verts, %d moved fully, %d partly" % (li, len(V), (w >= 1).sum(), ((w > 0) & (w < 1)).sum()))
    json.dump(res, open(outp, "w")); print("neck %.1f..%.1f cm, delta %.1f | %s" % (z0, z1, DELTA, " | ".join(st)))
