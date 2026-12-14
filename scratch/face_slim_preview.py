import sys, numpy as np, cv2
sys.path.insert(0, ".")
from scipy.spatial import cKDTree
D = "C:/Users/user/Documents/CharacterFix/work/oldslim/"
d = np.load(D + "faces.npz"); mp = np.load(D + "map.npz"); al = np.load(D + "aligned.npz")
AV = d["av"]; AF = d["af"]; am = d["am"]
A, Bal, z0, h = al["A"], al["Bal"], float(al["z0"]), float(al["h"])
ia = mp["ia"]
cx = np.median(A[:, 0]); cy = np.median(A[:, 1])
fz = (A[:, 2] - z0) / h
sm = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
w = sm(fz, 0.12, 0.25) * (1 - sm(fz, 0.55, 0.68))          # cheeks, jowls, jaw; not forehead/eyes, not the neck seam
w *= sm(np.abs(A[:, 0] - cx), 0.022, 0.05)                    # sides only: mouth, nose and chin keep their shape
w *= 1 - sm(A[:, 1], cy + 0.005, cy + 0.035)                  # front of the ears only
delta = (Bal - A)
delta[:, 2] = 0                                               # width and depth only, no height change
# smooth the change so wrinkles and identity details of the other face don't come across
tr = cKDTree(A); nb = tr.query_ball_point(A, 0.02)
ds = np.array([delta[n].mean(0) for n in nb]); ws = np.array([w[n].mean() for n in nb])
AMT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
disp = AMT * ds * ws[:, None]
np.save(D + "disp_%.2f.npy" % AMT, np.c_[A, disp])
S = A + disp
for fr in (0.55, 0.45, 0.38, 0.30, 0.22):
    m = np.abs(fz - fr) < 0.015
    print("height %.2f width %.1f -> %.1f cm (new Ismail %.1f)" % (fr, 100 * np.ptp(A[m, 0]), 100 * np.ptp(S[m, 0]), 100 * np.ptp(Bal[m, 0])))
# render before / after (head skin only)
V0 = AV.copy(); V1 = AV.copy(); V1[ia] = S
F = AF[am == 0]
from garmentfit.pipeline import get_renderer
from garmentfit.render.render import sheet
R = get_renderer(); shots = []
c = np.array([cx, cy, z0 + 0.45 * h])
for V in (V0, V1):
    R.clear_items(); R.add(V, F)
    for v in ("front", "threequarter"):
        shots.append(R.shot(v, center=c, half_h=0.15))
img = sheet(shots, label="old Ismail now | slimmed %d%% toward the new Ismail" % int(AMT * 100))
cv2.imwrite("C:/Users/user/AppData/Local/Temp/claude/1bd532a11e104c79/bb66811f-fcb5-414f-bfa3-276a874fdaf8/scratchpad/slim_preview.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
