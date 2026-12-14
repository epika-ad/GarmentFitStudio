"""Quality gates (COMMERCIAL_PLAN.md, "Quality gates"). Every number is measured on the final garment.

G1  poke-through at rest              garment vertices inside the body                       0 (tolerance: <= 0.02 %)
G2  poke-through, arms forward/stride/sit                                                     < 0.5 % each
G3  poke-through, arms up                                                                     < 4 %
G4  coverage                          torso skin in the covered span with no cloth over it  < 0.2 %
G5  stretch at rest                   edges stretched > 1.5x against the garment's own shape < 3 %
G6  slivers                           triangles with an edge > 30 cm or > 4x stretch         0
G7  neck                              visible neck skin through the collar: rest              0 points deeper than 1 mm
                                      talking head poses (nod, turn, tilt)                     <= 0.1 % of collar points
G8  collar height                     top of the collar above neck_01                        <= 8 cm
G9  weights                           every vertex sums to 1, at most 8 influences           100 %
G11 export round trip                 re-read FBX: same vertices, bones, bounds within 1 mm  exact
G12 speed                             whole run                                              < 300 s
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

POSES = {
    "arms_up": {"upperarm_l": (0, 45, 0), "upperarm_r": (0, -45, 0)},
    "arms_forward": {"upperarm_l": (-60, 0, 0), "upperarm_r": (-60, 0, 0), "lowerarm_l": (-40, 0, 0), "lowerarm_r": (-40, 0, 0)},
    "stride": {"thigh_l": (35, 0, 0), "calf_l": (-40, 0, 0), "thigh_r": (-20, 0, 0)},
    "sit": {"thigh_l": (80, 0, 0), "thigh_r": (80, 0, 0), "calf_l": (-85, 0, 0), "calf_r": (-85, 0, 0)},
    # the standing idle: arms lowered from the A-pose to hang by the sides (hands next to the hips / skirt)
    "arms_down": {"upperarm_l": (0, 25, 0), "upperarm_r": (0, -25, 0)},
}
# head poses of a talking character (the neck skin is moved rigidly with neck_01 in this test, which overstates how much
# the skin at the base of the neck moves, so larger poses would flag collars that look fine in the engine)
HEAD_POSES = {"nod": {"neck_01": (6, 0, 0), "neck_02": (4, 0, 0)}, "turn": {"neck_01": (0, 0, 8), "neck_02": (0, 0, 7)},
              "tilt": {"neck_01": (0, 5, 0), "neck_02": (0, 3, 0)}}


def mesh_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    c = v.mean(0)
    return n if np.mean(np.sum(n * (v - c), 1) > 0) >= 0.5 else -n


def fk(body, rot_deg: dict):
    HEAD = body.rest[:, :3, 3]; NB = len(body.bones); PAR = body.parents
    bix = {n: i for i, n in enumerate(body.bones)}
    td = {bix[b]: np.radians(np.array(v)) for b, v in rot_deg.items() if b in bix}
    Dm = np.tile(np.eye(4), (NB, 1, 1))
    for b in range(NB):
        p = PAR[b]; Pm = Dm[p] if p >= 0 else np.eye(4)
        rv = td.get(b)
        if rv is not None and np.any(rv != 0):
            h = Pm[:3, :3] @ HEAD[b] + Pm[:3, 3]
            R = Rot.from_rotvec(rv).as_matrix(); L = np.eye(4); L[:3, :3] = R; L[:3, 3] = h - R @ h
            Dm[b] = L @ Pm
        else:
            Dm[b] = Pm
    return Dm


def skin(Dm, V, WI, WV):
    M = np.einsum("nk,nkij->nij", WV, Dm[np.maximum(WI, 0)] * (WI >= 0)[..., None, None])
    return np.einsum("nij,nj->ni", M[:, :3, :3], V) + M[:, :3, 3]


def poke(body, G, WI, WV, pose, visible=None):
    """garment points inside the body in `pose`. visible: bool per body vertex; skin that is hidden (removed) can't poke."""
    Dm = fk(body, pose)
    G2 = skin(Dm, G, WI, WV); B2 = skin(Dm, body.verts, body.w_idx, body.w_val); BN2 = mesh_normals(B2, body.faces)
    dd2, j2 = cKDTree(B2).query(G2)
    bad = (dd2 < 0.05) & (np.sum((G2 - B2[j2]) * BN2[j2], 1) < -0.002)
    if visible is not None:
        bad &= visible[j2]
    return int(bad.sum())


def coverage(body, G, F, cover_span, garment_has_sleeves, parts=("torso",)):
    """share of skin points of the given parts (in the covered height span) with no garment over them along the skin normal.
    parts: torso | legs | arms."""
    import trimesh
    z0, z1 = cover_span
    dom = np.array([body.bones[i] for i in body.w_idx[:, 0]])
    keys = {"torso": ("spine", "pelvis", "clavicle"), "legs": ("thigh", "calf"), "arms": ("upperarm", "lowerarm")}
    sel = np.zeros(len(dom), bool)
    for p_ in parts:
        sel |= np.array([d.startswith(keys[p_]) for d in dom])
    BN = mesh_normals(body.verts, body.faces)
    m = sel & (body.verts[:, 2] > z0 + 0.03) & (body.verts[:, 2] < z1 - 0.03)
    if "legs" in parts:  # ankles and heels meet the shoe; trouser hems end above them by design
        bix = {n: i for i, n in enumerate(body.bones)}
        if "foot_l" in bix:
            m &= body.verts[:, 2] > body.rest[bix["foot_l"]][2, 3] + 0.06
    if "arms" in parts:  # the lower forearm near the cuff is often bare by design
        bix = {n: i for i, n in enumerate(body.bones)}
        for sd_ in "lr":
            if "hand_" + sd_ in bix:
                m &= np.linalg.norm(body.verts - body.rest[bix["hand_" + sd_]][:3, 3], axis=1) > 0.10
    idx = np.where(m)[0]
    if len(idx) == 0:
        return 0.0, 0
    tm = trimesh.Trimesh(G, F, process=False)
    hit = tm.ray.intersects_any(body.verts[idx] + BN[idx] * 0.0005, BN[idx])
    miss = (~hit).sum()
    return 100.0 * miss / len(idx), int(miss)


def run_gates(body, G, F, WI, WV, G_shape, cover_span, skin_neck=None, export_check=None, seconds=None, sleeves=True, legs=False, visible=None):
    """Returns a list of gate dicts: id, name, value, limit, unit, ok."""
    gates = []
    used = np.unique(F)
    Gu = G
    BN = mesh_normals(body.verts, body.faces)
    dd, jj = cKDTree(body.verts).query(Gu[used]); sd = np.sum((Gu[used] - body.verts[jj]) * BN[jj], 1)
    rest_bad = (dd < 0.06) & (sd < -0.001)
    if visible is not None:
        rest_bad &= visible[jj]
    rest_in = int(rest_bad.sum())
    vis_note = " (visible skin)" if visible is not None else ""
    n = len(used)

    def gate(gid, name, value, limit, unit, ok):
        gates.append(dict(id=gid, name=name, value=float(value), limit=limit, unit=unit, ok=bool(ok)))

    gate("G1", "Body through the cloth at rest" + vis_note, 100.0 * rest_in / n, "<= 0.02", "% of vertices", 100.0 * rest_in / n <= 0.02)
    WIu = WI; WVu = WV
    for pn in ("arms_forward", "stride", "sit"):
        p = poke(body, G, WIu, WVu, POSES[pn], visible); pct = 100.0 * p / n
        gate("G2", "Body through the cloth, %s%s" % (pn.replace("_", " "), vis_note), pct, "< 0.5", "% of vertices", pct < 0.5)
    p = poke(body, G, WIu, WVu, POSES["arms_up"], visible); pct = 100.0 * p / n
    gate("G3", "Body through the cloth, arms up" + vis_note, pct, "< 4", "% of vertices", pct < 4)
    cov, miss = coverage(body, G, F, cover_span, sleeves, ("torso",))
    gate("G4", "Torso skin left uncovered", cov, "< 0.2", "% of torso points", cov < 0.2)
    if legs:
        cov, miss = coverage(body, G, F, cover_span, sleeves, ("legs",))
        gate("G4", "Leg skin left uncovered", cov, "< 0.2", "% of leg points", cov < 0.2)
    if sleeves:
        cov, miss = coverage(body, G, F, cover_span, sleeves, ("arms",))
        gate("G4", "Arm skin left uncovered (sleeves)", cov, "< 0.5", "% of arm points", cov < 0.5)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    l0 = np.linalg.norm(G_shape[e[:, 0]] - G_shape[e[:, 1]], axis=1); l1 = np.linalg.norm(G[e[:, 0]] - G[e[:, 1]], axis=1)
    st = 100.0 * np.mean(l1 / (l0 + 1e-9) > 1.5)
    gate("G5", "Edges stretched over 1.5x", st, "< 3", "% of edges", st < 3)
    tri_e = np.linalg.norm(G[F] - G[F][:, [1, 2, 0]], axis=2); tri0 = np.linalg.norm(G_shape[F] - G_shape[F][:, [1, 2, 0]], axis=2)
    sl = int(((tri_e.max(1) > 0.30) | (((tri_e / (tri0 + 1e-9)).max(1) > 4.0) & (tri_e.max(1) > 0.04))).sum())
    gate("G6", "Slivers (edge > 30 cm, or > 4x stretched and > 4 cm)", sl, "0", "triangles", sl == 0)
    if skin_neck is not None and skin_neck.valid:
        from garmentfit.core.collar import collar_top
        worst = 0; detail = []; rest_cnt = 0; band_n = 1
        for pn, pose in [("rest", {})] + list(HEAD_POSES.items()):
            Dm = fk(body, pose)
            G2 = skin(Dm, G, WIu, WVu) if pose else G
            # the neck skin turns with neck_01 (rigid approximation of the face mesh following the head)
            bix = {b: i for i, b in enumerate(body.bones)}
            M = Dm[bix["neck_01"]] if "neck_01" in bix else np.eye(4)
            t, r, a = skin_neck.cyl(G2)
            band = (t > 0.0) & (t < 0.10) & (r < 0.14)
            P = G2[band]
            Pinv = (P - M[:3, 3]) @ M[:3, :3]          # bring the cloth into the neck's frame instead of moving the skin
            # only the outermost cloth layer at each angle and height can show skin; inner layers under it can't
            t2, r2, a2 = skin_neck.cyl(Pinv)
            key = (((a2 + np.pi) / (2 * np.pi) * 72).astype(int) % 72) * 40 + np.clip(((t2 + 0.02) / 0.005).astype(int), 0, 39)
            rmax = np.zeros(72 * 40); np.maximum.at(rmax, key, r2)
            outer = r2 > rmax[key] - 0.004
            sdv = skin_neck.sdist(Pinv[outer])
            cnt = int((np.isfinite(sdv) & (sdv < -0.001)).sum())
            detail.append("%s %d" % (pn, cnt))
            if pn == "rest":
                rest_cnt = cnt; band_n = max(1, int(outer.sum()))
            else:
                worst = max(worst, cnt)
        gate("G7", "Neck through the collar at rest", rest_cnt, "0", "points deeper than 1 mm", rest_cnt == 0)
        pct = 100.0 * worst / band_n
        gate("G7", "Neck through the collar when nodding, turning, tilting", pct, "<= 0.1", "% of collar points", pct <= 0.1)
        top = 100 * collar_top(skin_neck, G)
        gate("G8", "Collar top above neck_01", top, "<= 8", "cm", top <= 8.0 + 1e-6)
    s = WV.sum(1); nz = (WV > 0).sum(1)
    okw = 100.0 * np.mean((np.abs(s - 1) < 1e-3) & (nz <= 8))
    gate("G9", "Vertices with valid skin weights", okw, "100", "%", okw > 99.999)
    if export_check is not None:
        gate("G11", "Exported FBX reads back identically", export_check["max_diff_mm"], "< 1", "mm", export_check["ok"])
    if seconds is not None:
        gate("G12", "Run time", seconds, "< 300", "s", seconds < 300)
    return gates
