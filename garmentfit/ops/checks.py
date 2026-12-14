"""Checks shared by the operations: pose tests (cloth through the body) and check pictures of a body wearing one or more
skinned pieces."""
from __future__ import annotations

import os

import numpy as np

SKIN = (0.74, 0.56, 0.45)
PALETTE = [(0.36, 0.40, 0.50), (0.62, 0.58, 0.50), (0.30, 0.30, 0.33), (0.55, 0.36, 0.30), (0.42, 0.50, 0.40), (0.70, 0.68, 0.64),
           (0.25, 0.28, 0.38), (0.52, 0.46, 0.60)]
LIMITS = {"rest": 0.02, "arms_forward": 0.5, "stride": 0.5, "sit": 0.5, "arms_up": 4.0, "arms_down": 0.5}


def remap_weights(piece, body):
    """Weights of a piece skinned to (a copy of) body's skeleton, as indices into body.bones (matched by name)."""
    bix = {n: i for i, n in enumerate(body.bones)}
    rm = np.array([bix.get(n, -1) for n in piece.bones])
    WI = np.where(piece.w_idx >= 0, rm[np.maximum(piece.w_idx, 0)], -1)
    WV = np.where(WI >= 0, piece.w_val, 0).astype(np.float32)
    s = WV.sum(1, keepdims=True); WV = np.where(s > 0, WV / np.maximum(s, 1e-9), WV)
    missing = sorted({piece.bones[i] for i in np.unique(piece.w_idx[piece.w_idx >= 0]) if piece.bones[i] not in bix})
    return WI.astype(np.int32), WV, missing


def pose_gates(body, V, WI, WV, visible=None, poses=("rest", "arms_forward", "stride", "sit", "arms_up"), log=None):
    """Share of cloth points inside the visible body skin, per test pose, as quality-gate rows."""
    from garmentfit.core import qa
    rows = []
    n = max(1, len(V))
    for i, pn in enumerate(poses):
        bad = qa.poke(body, V, WI, WV, {} if pn == "rest" else qa.POSES[pn], visible=visible)
        pct = 100.0 * bad / n; lim = LIMITS[pn]
        ok = pct <= lim if pn == "rest" else pct < lim
        rows.append(dict(id="P%d" % (i + 1), name="Cloth inside the body: %s" % pn.replace("_", " "), value=round(pct, 3), unit="%",
                         limit=("<= %s %%" if pn == "rest" else "< %s %%") % lim, ok=bool(ok)))
        if log:
            log("pose %-13s %d cloth points inside the body (%.3f %%)" % (pn, bad, pct))
    return rows


def weight_gate(WV):
    s = WV.sum(1); ok = np.abs(s - 1) < 1e-3
    pct = 100.0 * ok.mean() if len(s) else 100.0
    return dict(id="W1", name="Valid skin weights", value=round(pct, 3), unit="%", limit="100 %", ok=bool(pct > 99.999))


def save_png(path, img):
    import cv2
    cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(path)
    return path


def matching_texture(model_path, textures):
    """The diffuse texture found next to a model, only when its name belongs to that model (Meshy: <model>.png); a folder's unrelated
    pictures (portraits, renders) are never used."""
    import os as _os
    t = (textures or {}).get("diffuse")
    if not t:
        return None
    stem = _os.path.splitext(_os.path.basename(model_path))[0].lower(); tn = _os.path.splitext(_os.path.basename(t))[0].lower()
    common = _os.path.commonprefix([stem, tn])
    return t if len(common) >= min(12, len(stem)) else None


def load_texture(path, size=2048):
    import cv2
    if not path or not os.path.isfile(path):
        return None
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return None
    return cv2.cvtColor(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def render_outfit(out_dir, body, body_faces, pieces, face=None, poses=("arms_forward", "sit"), label="", zooms=("collar", "feet")):
    """Check pictures: rest (front, side, back, three-quarter), close-ups and posed views.
    pieces: list of dicts V, F, uv (m,3,2) or None, mat (m,) or None, image (RGB) or None, WI, WV (body bone indices)."""
    from garmentfit.core import qa
    from garmentfit.pipeline import get_renderer
    from garmentfit.render.render import sheet
    cdir = os.path.join(out_dir, "check"); os.makedirs(cdir, exist_ok=True)
    R = get_renderer(); out = {}

    def add_all(Dm=None):
        R.clear_items()
        BV = body.verts if Dm is None else qa.skin(Dm, body.verts, body.w_idx, body.w_val)
        R.add(BV, body_faces, color=SKIN)
        if face is not None and Dm is None:
            R.add(face.verts, face.faces, color=SKIN)
        for k, pc in enumerate(pieces):
            V = pc["V"] if Dm is None else qa.skin(Dm, pc["V"], pc["WI"], pc["WV"])
            if pc.get("image") is not None:
                R.add(V, pc["F"], uv=pc.get("uv"), image=pc["image"])
            elif pc.get("mat") is not None and len(np.unique(pc["mat"])) > 1:
                for j, m in enumerate(np.unique(pc["mat"])):
                    sel = pc["mat"] == m
                    R.add(V, pc["F"][sel], color=PALETTE[(k * 3 + j) % len(PALETTE)])
            else:
                R.add(V, pc["F"], color=PALETTE[k % len(PALETTE)])

    add_all()
    out["rest"] = save_png(os.path.join(cdir, "rest.png"), sheet([R.shot(v) for v in ("front", "side", "back", "threequarter")], label=label or "Rest pose"))
    top = body.verts[:, 2].max() if face is None else max(body.verts[:, 2].max(), face.verts[:, 2].max())
    if "collar" in zooms:
        c = np.array([0.0, 0.0, top - 0.33])
        out["collar"] = save_png(os.path.join(cdir, "collar.png"), sheet([R.shot(v, center=c, half_h=0.17) for v in ("front", "front_left", "side", "back")], label="Collar"))
    if "head" in zooms:
        c = np.array([0.0, 0.0, top - 0.14])
        out["head"] = save_png(os.path.join(cdir, "head.png"), sheet([R.shot(v, center=c, half_h=0.17) for v in ("front", "front_left", "side", "back")], label="Head"))
    if "feet" in zooms:
        floor = min([body.verts[:, 2].min()] + [pc["V"][:, 2].min() for pc in pieces])
        c = np.array([0.0, 0.0, floor + 0.15])
        out["feet"] = save_png(os.path.join(cdir, "feet.png"), sheet([R.shot(v, center=c, half_h=0.19) for v in ("front", "front_left", "side", "back")], label="Feet"))
    for pn in poses:
        add_all(qa.fk(body, qa.POSES[pn]))
        out[pn] = save_png(os.path.join(cdir, "%s.png" % pn), sheet([R.shot(v) for v in ("front", "threequarter")], label=pn.replace("_", " ").capitalize()))
    R.clear_items()
    return out
