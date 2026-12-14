import numpy as np
D = "C:/Users/user/Documents/CharacterFix/work/oldslim/"
d = np.load(D + "faces.npz"); mp = np.load(D + "map.npz")
A = d["av"][mp["ia"]]; B = d["bv"][mp["ib"]]
# front direction: nose tip = most extreme point along y at mid-face height
for s in (1, -1):
    k = np.argmax(s * A[:, 1]); print("extreme y", s, A[k])
def umeyama(X, Y):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); Dm = np.eye(3); Dm[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ Dm @ Vt; s = (S * np.diag(Dm)).sum() / Xc.var(0).sum(); return s, R, my - s * R @ mx
zA = A[:, 2]; z0, z1 = np.percentile(zA, [5, 95]); h = z1 - z0
up = zA > z0 + 0.55 * h       # eyes, brow, forehead, nose bridge
s, R, t = umeyama(B[up], A[up]); Bal = (s * (R @ B.T)).T + t
print("scale new->old %.3f" % s)
for fr in (0.85, 0.75, 0.65, 0.55, 0.45, 0.38, 0.30, 0.22, 0.15):
    zz = z0 + fr * h; m = np.abs(zA - zz) < 0.006
    print("height %.2f  old width %.1f cm  new width %.1f cm  diff %+.1f cm  depth old %.1f new %.1f" % (fr, 100 * np.ptp(A[m, 0]), 100 * np.ptp(Bal[m, 0]), 100 * (np.ptp(Bal[m, 0]) - np.ptp(A[m, 0])), 100 * np.ptp(A[m, 1]), 100 * np.ptp(Bal[m, 1])))
np.savez(D + "aligned.npz", A=A, Bal=Bal, z0=z0, h=h)
