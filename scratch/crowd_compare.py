"""crowd_compare.py <crowd dir> <name>: original head (textured) vs the built MetaHuman face (clay), aligned on the nose tip, front + side."""
import sys, os, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png, load_texture
    d, n = sys.argv[1:3]; g = worker.call("load_garment", os.path.join(d, n + ".fbx")); mh = worker.call("load_garment", os.path.join(d, n, "mh_face.fbx"))
    def nose(V):
        m = (V[:, 2] > np.percentile(V[:, 2], 40)); c = V[m].mean(0); m2 = m & (np.abs(V[:, 0] - c[0]) < 0.015) & (V[:, 2] > V[m, 2].max() - 0.20); return V[m2][np.argmin(V[m2, 1])]
    U = np.loadtxt(os.path.join(d, n, "head_skin_ue.txt")); sk = np.c_[U[:, 0], -U[:, 1], U[:, 2]] / 100
    no = sk[np.argmin(sk[:, 1])]; nm = nose(mh.verts); Vm = mh.verts - nm + no
    R = get_renderer(); tiles = []
    R.clear_items()
    for k in np.unique(g.mat):
        tp = os.path.join(d, "%s_slot%d.png" % (n, k)); Fk = g.faces[g.mat == k]
        R.add(g.verts, Fk, uv=g.uv[g.mat == k], image=load_texture(tp)) if os.path.isfile(tp) else R.add(g.verts, Fk, color=(.6, .6, .6))
    c = no + np.array([0, 0.06, 0.01]); tiles += [R.shot(v, center=c, half_h=0.13) for v in ("front", "side")]
    R.clear_items(); R.add(Vm, mh.faces, color=(0.85, 0.70, 0.60)); tiles += [R.shot(v, center=c, half_h=0.13) for v in ("front", "side")]
    R.clear_items(); R.add(g.verts, g.faces, color=(0.5, 0.75, 0.95)); R.add(Vm, mh.faces, color=(0.95, 0.65, 0.5)); tiles += [R.shot(v, center=c, half_h=0.13) for v in ("front", "side")]
    save_png(os.path.join(d, n, "compare.png"), sheet(tiles, label="%s: original | MetaHuman | overlay (blue original, orange MH)" % n))
