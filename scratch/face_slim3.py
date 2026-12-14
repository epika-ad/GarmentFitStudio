import sys, numpy as np, cv2
sys.path.insert(0, ".")
from scipy.spatial import cKDTree
D = "C:/Users/user/Documents/CharacterFix/work/oldslim/"
d = np.load(D + "faces.npz"); mp = np.load(D + "map.npz"); al = np.load(D + "aligned.npz")
AV, AF, am, ia = d["av"], d["af"], d["am"], mp["ia"]
A, Bal, z0, h = al["A"], al["Bal"], float(al["z0"]), float(al["h"])
cx = np.median(A[:, 0]); ymin = A[:, 1].min()
fz = (A[:, 2] - z0) / h
def sm(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
# lower face only: full from the jaw line up to under the cheekbones, fading out before the cheekbones (fz ~0.55+)
wz = sm(fz, 0.10, 0.20) * (1 - sm(fz, 0.42, 0.54))
wx = sm(np.abs(A[:, 0] - cx), 0.018, 0.045)               # sides: mouth, chin and nose keep their shape
wy = 1 - sm(A[:, 1] - ymin, 0.17, 0.21)                   # in front of the ears and the back of the jaw
w = wz * wx * wy
tr = cKDTree(A); nb = tr.query_ball_point(A, 0.015)
ws = np.array([w[n].mean() for n in nb])
dn = Bal - A; dn[:, 2] = 0; dns = np.array([dn[n].mean(0) for n in nb])
side = np.sign(A[:, 0] - cx)
def slim(extra):
    disp = dns * ws[:, None]                               # the new Ismail's lower-face shape
    disp[:, 0] += -side * np.abs(A[:, 0] - cx) * extra * ws  # plus a little extra narrowing toward the centre line
    return disp
opts = [(0.0, "now"), (0.0, "slim 35"), (0.0, "slim 50"), (0.0, "new shape")]
AMTS = {"now": 0, "slim 35": 0.35, "slim 50": 0.5, "new shape": 1.0}
from garmentfit.pipeline import get_renderer
from garmentfit.render.render import sheet
R = get_renderer(); shots = []; F = AF[am == 0]; c = np.array([cx, np.median(A[:, 1]), z0 + 0.42 * h])
for i, (ex, lab) in enumerate(opts):
    S = A + AMTS[lab] * slim(ex)
    m = (np.abs(fz - 0.32) < 0.02) & (A[:, 1] - ymin < 0.17)
    print("%-15s lower-face width %.1f cm, cheekbone width %.1f cm, max move %.1f mm" % (lab, 100 * np.ptp(S[m, 0]),
          100 * np.ptp(S[(np.abs(fz - 0.6) < 0.02) & (A[:, 1] - ymin < 0.17), 0]), 1000 * np.abs(S - A).max()))
    if i: np.save(D + "disp_%s.npy" % lab.replace(" ", "_").replace("+", "p").replace("%", ""), np.c_[A, S - A])
    V = AV.copy(); V[ia] = S; R.clear_items(); R.add(V, F); shots.append(R.shot("front", center=c, half_h=0.13))
img = sheet(shots, label="now | a little (35%) | 50% | the new Ismail's shape (too much)   - cheekbones kept")
cv2.imwrite("C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad/slim3.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
