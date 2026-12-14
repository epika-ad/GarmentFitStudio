"""fez_fit.py <hat fbx> <face fbx> <out npz> [body fbx]: an existing hat model (Ismail's fez) set on a head, shape kept: one uniform scale,
one tilt, one placement. The brim opening is matched to the head section on the hat line (just above the brow at the front, at the
occiput at the back) plus 5 mm. The head reference comes from the face itself (crown, nose), so it works on the shared-body officials.
Writes G, F, uv, mat, names (material slots kept) + a 4-view check png."""
import sys, os, math, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    from garmentfit.library import Library
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    from garmentfit.ops.checks import save_png
    hatf, facef, out = sys.argv[1:4]; bf = sys.argv[4] if len(sys.argv) > 4 else Library().files("Officials (O06)")["body"]
    body = worker.call("load_body", bf); fv, ff = worker.call("load_face", facef, body); g = worker.call("load_garment", hatf)
    V = g.verts.copy()
    # the model is tilted in its own file: find its axis (shortest principal direction of the felt), brim = wider end; stand it
    # upright on that axis and turn it so the tassel hangs at the back (+Y)
    def rotm(a, b):
        a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c_ = float(a @ b)
        if np.linalg.norm(v) < 1e-9: return np.eye(3) if c_ > 0 else np.diag([1, -1, -1.0])
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c_)
    fi = np.unique(g.faces[g.mat == 0]); cf = V[fi].mean(0); _, _, Vt = np.linalg.svd(V[fi] - cf, full_matrices=False); a = Vt[2]
    t = (V[fi] - cf) @ a; r = np.linalg.norm((V[fi] - cf) - np.outer(t, a), axis=1)
    if r[t < np.percentile(t, 10)].mean() < r[t > np.percentile(t, 90)].mean(): a = -a          # a points from the wide brim to the top
    V = (V - cf) @ rotm(a, np.array([0, 0, 1.0])).T
    tas = np.unique(g.faces[g.mat == 1]) if (g.mat == 1).any() else None
    if tas is not None:
        d = V[tas].mean(0); ang = math.atan2(d[0], d[1]); cz, sz = math.cos(ang), math.sin(ang)
        V = V @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]).T                                   # tassel side -> +Y
    print("fez axis tilt in its file: %.1f deg" % math.degrees(math.acos(abs(a[2]))))
    m = np.abs(fv[:, 0] - fv[:, 0].mean()) < 0.02; nose = fv[m][np.argmin(fv[m, 1])]; crown = fv[:, 2].max()
    zf = nose[2] + 0.050 + float(os.environ.get("BRIM_UP", "0.0"))            # brim height at the front (just above the brow)
    zb = crown - 0.135                                                          # brim height at the back (above the occiput)
    # head section on the tilted plane through (front zf, back zb)
    yf = fv[(np.abs(fv[:, 2] - zf) < 0.004) & m][:, 1].min() if ((np.abs(fv[:, 2] - zf) < 0.004) & m).any() else nose[1]
    head = fv[fv[:, 2] > zb - 0.03]; yb = head[:, 1].max()
    tilt = math.atan2(zf - zb, yb - yf)                                         # front higher -> negative pitch around x
    def plane_z(y): return zb + (yb - y) / (yb - yf) * (zf - zb)
    band = fv[np.abs(fv[:, 2] - plane_z(fv[:, 1])) < 0.006]
    band2 = fv[np.abs(fv[:, 2] - plane_z(fv[:, 1]) - 0.025) < 0.006]                     # 2.5 cm higher: above the ears
    hw, hd = np.ptp(band2[:, 0]) + 0.006, np.ptp(band[:, 1]); hc = np.array([band[:, 0].mean(), (band[:, 1].min() + band[:, 1].max()) / 2, plane_z((band[:, 1].min() + band[:, 1].max()) / 2)])
    # fez brim opening: the lowest ring of the felt (material 0)
    felt = np.unique(g.faces[g.mat == 0]) if (g.mat == 0).any() else np.arange(len(V))
    zmin = V[felt, 2].min(); ring = V[felt][V[felt, 2] < zmin + 0.004]
    rw, rd = np.ptp(ring[:, 0]), np.ptp(ring[:, 1]); rc = np.array([ring[:, 0].mean(), (ring[:, 1].min() + ring[:, 1].max()) / 2, zmin])
    PAD = float(os.environ.get("FEZ_PAD", "0.010")); s = float(np.sqrt(((hw + PAD) / rw) * ((hd + PAD) / rd)))
    ca, sa = math.cos(-tilt), math.sin(-tilt); Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    G = ((V - rc) * s) @ Rx.T + hc
    # no skull point may be outside the fez: small lift steps along the fez axis if needed
    from garmentfit.core.wrapfit import ray_gaps
    cen = hc + Rx @ np.array([0, 0, 0.01]); skull = fv[fv[:, 2] > plane_z(fv[:, 1]) + 0.020]; ax = Rx @ np.array([0, 0, 1.0]); lift = 0.0
    for _ in range(int(os.environ.get("FEZ_LIFTS", "3"))):   # at most 6 mm by default: the head tuck draws the last skull points inside
        gap = ray_gaps(G + ax * lift, g.faces, skull, cen)
        if np.isfinite(gap).mean() > 0.998: break
        lift += 0.002
    G = G + ax * lift; gap = ray_gaps(G, g.faces, skull, cen); fin = np.isfinite(gap)
    info = dict(scale=round(s, 3), tilt_deg=round(math.degrees(tilt), 1), lift_mm=round(1000 * lift, 1), skull_outside_pct=round(100 * (1 - fin.mean()), 2),
                head_w_cm=round(100 * hw, 1), head_d_cm=round(100 * hd, 1))
    print("fez fit:", info)
    np.savez(out, G=G, F=g.faces, uv=g.uv, mat=g.mat, names=np.array(g.material_names))
    R = get_renderer(); R.clear_items(); R.add(fv, ff, color=(0.78, 0.62, 0.52))
    for k, col in ((0, (0.55, 0.08, 0.09)), (1, (0.1, 0.1, 0.1))):
        if (g.mat == k).any(): R.add(G, g.faces[g.mat == k], color=col)
    save_png(out.replace(".npz", ".png"), sheet([R.shot(v, center=np.array([hc[0], hc[1], hc[2] - 0.02]), half_h=0.17) for v in ("front", "front_left", "side", "back")], label=str(info)))
