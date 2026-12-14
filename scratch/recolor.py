"""recolor.py <in.png> <out.png> <variant> <suit|folk>: a smooth whole-garment colour change. Suits: navy / charcoal / dark
olive cloth, shirts stay white. Folk: only the coloured accents change (red -> navy / green / black), wool and linen stay cream."""
import sys, cv2, numpy as np
src, dst, v, fam = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
im = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_UNCHANGED); bgr = im[..., :3]
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32); H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
if fam == "suit":
    keep = sm((V - 170) / 50) * sm((70 - S) / 40)                      # white shirt, collar, cuffs
    P = {1: (220, 1.1, 0.85), 2: (0, 0.2, 0.75), 3: (75, 0.8, 0.85)}[v]   # navy, charcoal, dark olive (hue target in degrees, sat x, val x)
    m = 1 - keep
else:
    m = sm((S - 70) / 50)                                              # only the saturated accents (red sashes, vests, braid)
    P = {1: (225, 0.9, 0.7), 2: (130, 0.8, 0.65), 3: (0, 0.15, 0.45)}[v]   # navy, green, black (degrees)
hue_t = P[0] / 2.0
Hn = np.where(P[1] > 0.3, (H + (hue_t - np.median(H[m > 0.5]) if (m > 0.5).any() else 0)) % 180, H)
hsv2 = np.stack([H * (1 - m) + Hn * m, S * (1 - m) + np.clip(S * P[1], 0, 255) * m, V * (1 - m) + np.clip(V * P[2], 0, 255) * m], -1)
out = cv2.cvtColor(hsv2.astype(np.uint8), cv2.COLOR_HSV2BGR)
if im.shape[2] == 4: out = np.dstack([out, im[..., 3]])
cv2.imencode(".png", out)[1].tofile(dst); print("recolor", fam, v, "->", dst)
