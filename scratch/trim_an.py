import sys, numpy as np, cv2, collections
sys.path.insert(0, ".")
from garmentfit.io import worker
if __name__ == "__main__":
    b = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/newism/trim/ismail_body.fbx")
    print("verts", b.verts.shape, "faces", b.faces.shape, "uv", None if b.uv is None else b.uv.shape, "bones", len(b.bones))
    m = cv2.imdecode(np.fromfile("C:/Users/user/Downloads/transfer-01a1c291/MileMask.png", np.uint8), cv2.IMREAD_GRAYSCALE).astype(float) / 255
    H, W = m.shape
    uvc = b.uv.mean(1); u = np.clip((uvc[:, 0] % 1) * W, 0, W - 1).astype(int); v = np.clip((1 - uvc[:, 1] % 1) * H, 0, H - 1).astype(int)
    val = m[v, u]; white = val > 0.5
    dom = np.array([b.bones[b.w_idx[f, 0]] for f in b.faces[:, 0]])
    for name, sel in (("white", white), ("black", ~white)):
        c = collections.Counter(d.split("_")[0] for d in dom[sel]); print(name, sel.sum(), c.most_common(12))
    np.save("C:/Users/user/Documents/CharacterFix/work/newism/trim/white.npy", white)
