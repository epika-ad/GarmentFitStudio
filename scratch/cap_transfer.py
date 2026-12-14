"""cap_transfer.py <hat fitted on source> <source character> <target face fbx> <out>: keep exactly how the cap sat on its source
head (Isa's approved qeleshe) and carry it to the target head: same place relative to the head joint, one uniform scale from the
skull size (width and depth at the hat line), then a small lift until no skull point is outside."""
import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.core.wrapfit import ray_gaps
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png
    hatf, srcname, facef, out = sys.argv[1:5]
    L = Library(); sf = L.files(srcname)
    sb = worker.call("load_body", sf["body"]); sfv, _ = worker.call("load_face", sf["face"], sb)
    tb = worker.call("load_body", L.files("Officials (O06)")["body"]); tfv, tff = worker.call("load_face", facef, tb)
    g = worker.call("load_garment", hatf)
    hs = sb.rest[sb.bones.index("head")][:3, 3]; ht = tb.rest[tb.bones.index("head")][:3, 3]
    def size(fv, hj):
        b = fv[np.abs(fv[:, 2] - (hj[2] + 0.08)) < 0.01]; return np.ptp(b[:, 0]), np.ptp(b[:, 1])
    ws, ds = size(sfv, hs); wt, dt = size(tfv, ht); s = float(np.sqrt((wt / ws) * (dt / ds)))
    G = (g.verts - hs) * s + ht
    cen = ht + np.array([0, 0, 0.06]); skull = tfv[tfv[:, 2] > G[:, 2].min() + 0.01]
    lift = 0.0
    for _ in range(int(__import__("os").environ.get("LIFTSTEPS", "30"))):
        gap = ray_gaps(G + [0, 0, lift], g.faces, skull, cen)
        if np.isfinite(gap).mean() > 0.995: break
        lift += 0.002
    G = G + [0, 0, lift]; gap = ray_gaps(G, g.faces, skull, cen); fin = np.isfinite(gap)
    info = dict(scale=round(s, 4), lift_mm=round(1000 * lift, 1), skull_outside_pct=round(100 * (1 - fin.mean()), 2), gap_median_mm=round(1000 * float(np.median(gap[fin])), 1))
    print("cap transfer:", info)
    np.savez(out + ".npz", G=G, F=g.faces, uv=g.uv, mat=g.mat, names=np.array(g.material_names))
    R = get_renderer(); R.clear_items(); R.add(tfv, tff, color=(0.74, 0.56, 0.45)); R.add(G, g.faces, color=(0.92, 0.91, 0.86))
    save_png(out + ".png", sheet([R.shot(v, center=np.array([0, 0, ht[2] + 0.05]), half_h=0.16) for v in ("front", "front_left", "side", "back")], label=str(info)))
