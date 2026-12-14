"""skinpanel.py <run dir> <body fbx> [--dry]: 13 Nov. Tripo outfits carry painted SKIN around the collar / upper chest (the generated
person's own neck), which shows as flat beige panels next to the real MetaHuman neck. This makes those texels see-through.

Only triangles near the neck count (within NECK_R of the neck_01 bone, from below the collarbones up), so shirt fabric elsewhere is
never touched. Skin reference = median Lab of the skin-hued triangles in that zone (hue 5-35 deg, saturation 0.15-0.65); a triangle
is skin when its mean colour is within SKIN_DE of that reference. Their UV triangles are filled with alpha 0 in the colour texture
(the original is kept as *_D_noskinmask.png). The importer turns an RGBA colour map into a masked two-sided material."""
import sys, os, numpy as np; sys.path.insert(0, ".")

def main():
    import cv2
    from garmentfit.io import worker

    run, bodyf = sys.argv[1], sys.argv[2]; dry = "--dry" in sys.argv
    R_ = float(os.environ.get("NECK_R", "0.17")); DE = float(os.environ.get("SKIN_DE", "16")); DOWN = float(os.environ.get("NECK_DOWN", "0.20"))
    stem = os.path.basename(os.path.normpath(run)); fbx = os.path.join(run, stem + ".fbx"); tex = os.path.join(run, "textures", stem + "_D.png")
    orig = tex.replace("_D.png", "_D_noskinmask.png")
    if not os.path.isfile(orig): cv2.imencode(".png", cv2.imread(tex, cv2.IMREAD_UNCHANGED))[1].tofile(orig)
    img = cv2.imread(orig, cv2.IMREAD_UNCHANGED); rgb = img[:, :, :3]; H, W = rgb.shape[:2]
    g = worker.call("load_garment", fbx); b = worker.call("load_body", bodyf)
    names = [str(n) for n in b.bones]; ni = names.index("neck_01") if "neck_01" in names else -1
    wi, wv = np.asarray(b.w_idx), np.asarray(b.w_val); sel = ((wi == ni) * wv).sum(1) > 0.5 if ni >= 0 else np.zeros(len(b.verts), bool)
    top = b.verts[b.verts[:, 2] > b.verts[:, 2].max() - 0.02]; neck = top.mean(0) if len(top) > 10 else None   # the body mesh ends at the neck: its top ring
    bw = wi
    if neck is None or not (1.0 < neck[2] < 1.9): print("neck bone not found / odd height: %s (bind_world %s)" % (neck, bw.shape)); return
    C = g.verts[g.faces].mean(1)                                               # face centroids
    zone = (np.linalg.norm((C - neck)[:, :2], axis=1) < R_) & (C[:, 2] > neck[2] - DOWN)
    uvc = g.uv.mean(1); px = np.clip((uvc[:, 0] * (W - 1)).astype(int), 0, W - 1); py = np.clip(((1 - uvc[:, 1]) * (H - 1)).astype(int), 0, H - 1)
    col = rgb[py, px].astype(np.uint8)
    lab = cv2.cvtColor(col.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    hsv = cv2.cvtColor(col.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    hue = hsv[:, 0] * 2; sat = hsv[:, 1] / 255; val = hsv[:, 2] / 255
    skinish = zone & (hue > 5) & (hue < 35) & (sat > 0.15) & (sat < 0.55) & (lab[:, 0] > 130) & (lab[:, 1] > 133)   # light, pinkish: skin, not brown cloth
    if skinish.sum() < 20: print("%s: no painted skin near the neck (%d candidate triangles) -> unchanged" % (stem, skinish.sum())); return
    ref = np.median(lab[skinish], 0)
    skin = zone & (np.linalg.norm(lab - ref, axis=1) < DE) & (sat > 0.12) & (lab[:, 0] > 125) & (lab[:, 1] > 132)
    if os.environ.get("PREVIEW"):
        pv = rgb.copy()
        for f in np.where(skin)[0]:
            t = np.stack([g.uv[f, :, 0] * (W - 1), (1 - g.uv[f, :, 1]) * (H - 1)], 1).round().astype(np.int32); cv2.fillConvexPoly(pv, t, (255, 0, 255))
        cv2.imwrite(os.environ["PREVIEW"], cv2.resize(pv, (1024, 1024)))
    print("%s: neck at %s, zone %d tris, skin-hued %d, masked %d (ref Lab %s)" % (stem, neck.round(3), zone.sum(), skinish.sum(), skin.sum(), ref.round(0)))
    if dry: return
    alpha = img[:, :, 3].copy() if img.shape[2] == 4 else np.full((H, W), 255, np.uint8)
    for f in np.where(skin)[0]:
        t = np.stack([g.uv[f, :, 0] * (W - 1), (1 - g.uv[f, :, 1]) * (H - 1)], 1).round().astype(np.int32)
        cv2.fillConvexPoly(alpha, t, 0)
    alpha = cv2.erode(alpha, np.ones((3, 3), np.uint8))                          # 1-2 px margin so no beige rim stays
    cv2.imencode(".png", np.dstack([rgb, alpha]))[1].tofile(tex); print("written RGBA", tex)


if __name__ == "__main__":
    main()
