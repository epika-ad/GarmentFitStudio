"""Texture processing for AI-generated garments.

- copy and limit size (4096 by default; Meshy ships 8K);
- normal map: flip the green channel (Meshy writes OpenGL-style normals; Unreal expects DirectX-style, and the
  unflipped map drew dark streaks in folds on the folk dress);
- speck clean (optional): small bright smears on dark cloth next to UV island borders (the Dapper Don bow tie) are
  repainted from the surrounding cloth. Thin bright details away from borders (watch chains, buttons) are kept.
"""
from __future__ import annotations

import os

import numpy as np


def _read(path):
    import cv2
    data = np.fromfile(path, np.uint8)            # works with non-ASCII paths on Windows
    im = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise ValueError("Can't read texture %s" % path)
    return im


def _write(path, im):
    import cv2
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", im)
    buf.tofile(path)


def limit(im, max_size):
    import cv2
    h, w = im.shape[:2]
    s = max_size / max(h, w)
    return cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else im


def island_mask(uv, size):
    import cv2
    h, w = size
    mask = np.zeros((h, w), np.uint8)
    pts = np.round(np.stack([uv[..., 0] % 1.0 * (w - 1), (1 - uv[..., 1] % 1.0) * (h - 1)], -1)).astype(np.int32)
    for t in pts:
        cv2.fillConvexPoly(mask, t, 255)
    return mask


def clean_specks(im, uv, log=print, max_area=0.00002, border_px=6):
    """Bright blobs on dark cloth, small, near an island border -> inpainted. Returns (image, count)."""
    import cv2
    h, w = im.shape[:2]
    bgr = im[..., :3]
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    mask = island_mask(uv, (h, w))
    inner = cv2.erode(mask, np.ones((3, 3), np.uint8))
    border = cv2.dilate(cv2.subtract(mask, inner), np.ones((2 * border_px + 1,) * 2, np.uint8))
    local = cv2.blur(L, (31, 31))
    bright = ((L > local + 45) & (L > 120) & (mask > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bright, 8)
    fix = np.zeros((h, w), np.uint8); cnt = 0
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        if area > max_area * h * w:
            continue
        blob = lab[y:y + hh, x:x + ww] == i
        if not (border[y:y + hh, x:x + ww][blob] > 0).any():
            continue
        ring = cv2.dilate(blob.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        ring &= ~blob
        if ring.any() and np.median(L[y:y + hh, x:x + ww][ring]) < 70:
            fix[y:y + hh, x:x + ww][blob] = 255; cnt += 1
    if cnt:
        fix = cv2.dilate(fix, np.ones((3, 3), np.uint8))
        bgr = cv2.inpaint(bgr, fix, 3, cv2.INPAINT_TELEA)
        im = np.dstack([bgr, im[..., 3:]]) if im.shape[2] == 4 else bgr
    log("texture: %d bright specks on dark cloth repainted" % cnt)
    return im, cnt


def process_textures(textures: dict, out_dir: str, base: str, uv=None, max_size=4096, flip_normal_green=True, speck_clean=True, log=print):
    """Write processed textures into out_dir as <base>_D.png, _N.png, _R.png, _M.png. Returns role -> path."""
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    suffix = {"diffuse": "D", "normal": "N", "roughness": "R", "metallic": "M"}
    for role, src in textures.items():
        if role not in suffix:
            continue
        im = _read(src)
        im = limit(im, max_size)
        if role == "normal" and flip_normal_green and im.ndim == 3:
            im = im.copy(); im[..., 1] = 255 - im[..., 1]   # BGR: index 1 is green
        if role == "diffuse" and speck_clean and uv is not None and im.ndim == 3:
            alpha = im[..., 3].copy() if im.shape[2] == 4 else None
            im, _ = clean_specks(np.ascontiguousarray(im[..., :3]), uv, log)
            if alpha is not None:
                im = np.dstack([im[..., :3], alpha])   # keep the see-through mask (cut edges)
        dst = os.path.join(out_dir, "%s_%s.png" % (base, suffix[role]))
        _write(dst, im)
        out[role] = dst
    return out
