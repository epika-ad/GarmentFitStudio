# hero_pose_view.py <input dir> <name> <run dir> <tucked face npy or -> <out png> [pose json]: 14 Nov. The EXPORTED outfit + hidden
# body + tucked face, skinned into the hero's real Unreal idle: neck front / 3-4 / side / back close-ups and a full front/back.
import sys, os, numpy as np, cv2
sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.core import qa, uepose
    from garmentfit.core.weightrules import remap_to_body, _sparse
    I, C, run, tucked, out = sys.argv[1:6]
    posej = sys.argv[6] if len(sys.argv) > 6 else "%s/idle_%s.json" % (I, C)
    body = worker.call("load_body", "%s/%s_body.fbx" % (I, C)); facef = "%s/%s_face.fbx" % (I, C)
    fv, ff = worker.call("load_face", facef, body)
    if tucked != "-": fv = np.load(tucked)
    FWI, FWV = _sparse(remap_to_body(worker.call("load_body", facef), body), 8)
    n = os.path.basename(run.rstrip("/"))
    bh = worker.call("load_body", "%s/%s_body_hidden.fbx" % (run, n)); g = worker.call("load_body", "%s/%s.fbx" % (run, n))
    D = uepose.load(posej, body)[0]
    def remap(m):   # the exported FBX lists its own bones: map its weight indices onto the body's bone order by name
        bi = {n: i for i, n in enumerate(body.bones)}; mp = np.array([bi.get(n, 0) for n in m.bones]); return mp[m.w_idx], m.w_val
    sk = lambda V, WI, WV: qa.skin(D, V, WI, WV)
    R = get_renderer(); R.clear_items()
    skin = np.full((4, 4, 3), (205, 160, 135), np.uint8)
    R.add(sk(fv, FWI, FWV), ff, uv=np.zeros((len(ff), 3, 2), np.float32), image=skin)
    R.add(sk(bh.verts, *remap(bh)), bh.faces, uv=np.zeros((len(bh.faces), 3, 2), np.float32), image=skin)
    GP = sk(g.verts, *remap(g))
    cols = [(70, 70, 95), (235, 235, 235), (150, 60, 60), (60, 90, 60), (35, 35, 45), (90, 70, 50), (110, 85, 60), (80, 60, 40), (60, 45, 30), (100, 80, 55)]
    for k in range(max(1, len(g.material_names))):
        m = (np.asarray(g.mat) == k) if len(g.material_names) else np.ones(len(g.faces), bool)
        if m.any():
            R.add(GP, g.faces[m], uv=np.zeros((m.sum(), 3, 2), np.float32), image=np.full((4, 4, 3), cols[k % len(cols)], np.uint8))
    for k_, xp in enumerate([x for x in os.environ.get("EXTRA", "").split(",") if x]):   # e.g. the shami (skinned FBX)
        xm = worker.call("load_body", xp); R.add(sk(xm.verts, *remap(xm)), xm.faces, uv=np.zeros((len(xm.faces), 3, 2), np.float32), image=np.full((4, 4, 3), (120, 95, 80), np.uint8))
    # neck centre in the pose: skin the neck_01 joint position with the joint's own transform
    bi = body.bones.index("neck_01"); c = (D[bi] @ np.r_[body.rest[bi][:3, 3], 1.0])[:3] + np.array([0, 0, -0.03])
    top = [R.shot(v, center=c, half_h=0.14) for v in ("front", "front_left", "side", "back")]
    full = [R.shot(v) for v in ("front", "side", "back", "threequarter")]
    a = sheet(top, label=C + " in the Unreal idle: neck"); b = sheet(full, label=C + " in the Unreal idle")
    w = max(a.shape[1], b.shape[1]); pad = lambda x: np.pad(x, ((0, 0), (0, w - x.shape[1]), (0, 0)))
    cv2.imwrite(out, cv2.cvtColor(np.vstack([pad(a), pad(b)]), cv2.COLOR_RGB2BGR))
