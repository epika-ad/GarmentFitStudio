"""clean_cloth_tex.py <in png> <out png>: plain cloth from an AI texture with baked shadows / hair / skin patches (12 Nov, Tripo hijab).
Every pixel becomes the cloth's own median colour, keeping only the fine weave detail (small-scale luminance) of the light areas."""
import sys, cv2, numpy as np
i = cv2.imdecode(np.fromfile(sys.argv[1], np.uint8), 1).astype(np.float32) / 255
L = i.mean(2); light = L > np.percentile(L, 40)
base = np.median(i[light], 0)
Ls = np.where(light, L, np.median(L[light]))                               # dark islands replaced before measuring detail
detail = Ls - cv2.GaussianBlur(Ls, (0, 0), 6)                              # fine weave only, no folds, no patches
out = np.clip(base[None, None, :] * (1 + 1.2 * np.clip(detail, -0.08, 0.08))[..., None], 0, 1)
cv2.imencode(".png", (out * 255).astype(np.uint8))[1].tofile(sys.argv[2]); print("base colour", (base * 255).round())
