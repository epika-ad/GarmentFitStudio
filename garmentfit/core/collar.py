"""Collar fitting against the real neck skin (ported from the prototype's gf_collar_hug.py).

Rules learned on the Vlora 1912 garments (see COMMERCIAL_PLAN.md):
1. measure the neck from the face mesh (a MetaHuman's neck skin is in the face);
2. a stand collar taller than ~8 cm above neck_01 is lowered to 7.5 cm first, keeping its shape;
3. never pull a collar in; push out only where the neck comes through;
4. one push per angle around the neck, applied to every layer at that angle (ring mode), outer layer decides, max 2.5 cm;
5. the front (tie knot, collar points) is protected: 20 deg either side of the chin, ramping in over 40 deg;
6. the top of the collar takes up to 60 % neck_01 weight, so the collar follows the head.
"""
from __future__ import annotations

import numpy as np


class NeckSkin:
    """Signed distance to the neck skin and the skin radius around the neck axis."""

    def __init__(self, verts, faces, n1, head):
        import trimesh
        self.mesh = trimesh.Trimesh(verts, faces, process=False)
        self.n1 = n1; ax = head - n1; self.ax = ax / np.linalg.norm(ax)
        e1 = np.cross(self.ax, [0, 1.0, 0]); self.e1 = e1 / np.linalg.norm(e1); self.e2 = np.cross(self.ax, self.e1)
        ft, fr, fa = self.cyl(verts)
        self.ft, self.fr, self.fa = ft, fr, fa
        TB = np.arange(-0.06, 0.15, 0.01); NA = 36
        skin = np.full((len(TB), NA), np.nan)
        ok = fr < 0.11
        ai = ((fa + np.pi) / (2 * np.pi) * NA).astype(int) % NA
        for i, t0 in enumerate(TB):
            m = ok & (np.abs(min(t0, 0.085) - ft) < 0.012)
            if not m.any():
                continue
            mx = np.full(NA, np.nan)
            for a in np.unique(ai[m]):
                mx[a] = fr[m & (ai == a)].max()
            skin[i] = mx
        for i in range(len(TB)):
            good = ~np.isnan(skin[i])
            if good.sum() >= 3:
                skin[i] = np.interp(np.arange(NA), np.where(good)[0], skin[i][good], period=NA)
        for a in range(NA):
            good = ~np.isnan(skin[:, a])
            if good.any():
                skin[:, a] = np.interp(np.arange(len(TB)), np.where(good)[0], skin[:, a][good])
        self.TB, self.NA, self.skin = TB, NA, np.nan_to_num(skin, nan=0.06)
        cm = (ft > 0.09) & (ft < 0.13) & (fr < 0.14)
        self.chin = fa[cm][np.argmax(fr[cm])] if cm.any() else np.pi / 2     # angle of the chin side (front)
        self.valid = ok.sum() > 200

    def cyl(self, P):
        d = P - self.n1; t = d @ self.ax; q = d - np.outer(t, self.ax)
        return t, np.linalg.norm(q, axis=1), np.arctan2(q @ self.e2, q @ self.e1)

    def radius(self, t, a):
        TB, NA, S = self.TB, self.NA, self.skin
        ti = np.clip((t - TB[0]) / 0.01, 0, len(TB) - 1.001); i0 = ti.astype(int); f = ti - i0
        aj = ((a + np.pi) / (2 * np.pi) * NA) % NA; j0 = aj.astype(int) % NA; j1 = (j0 + 1) % NA; g = aj - np.floor(aj)
        i1 = np.minimum(i0 + 1, len(TB) - 1)
        return (S[i0, j0] * (1 - f) + S[i1, j0] * f) * (1 - g) + (S[i0, j1] * (1 - f) + S[i1, j1] * f) * g

    def sdist(self, P, max_d=0.08):
        """signed distance to the skin (negative = inside), inf beyond max_d."""
        out = np.full(len(P), np.inf)
        if len(P) == 0:
            return out
        cp, d, tri = self.mesh.nearest.on_surface(P)
        s = np.sum((P - cp) * self.mesh.face_normals[tri], 1)
        ok = d < max_d
        out[ok] = np.sign(s[ok]) * d[ok]
        return out

    def front_weight(self, a, skip_deg=20.0, ramp_deg=40.0):
        df = np.degrees(np.abs(((a - self.chin + np.pi) % (2 * np.pi)) - np.pi))
        return np.clip((df - skip_deg) / ramp_deg, 0, 1)


def collar_top(skin: NeckSkin, G):
    t, r, a = skin.cyl(G)
    near = r < skin.radius(t, a) + 0.06
    return float(t[near].max()) if near.any() else 0.0


def poke_report(skin: NeckSkin, G):
    """points of the collar band inside the neck skin, per side."""
    t, r, a = skin.cyl(G)
    band = (t > 0.0) & (t < 0.10) & (r < 0.14)
    sd = skin.sdist(G[band])
    inside = np.isfinite(sd) & (sd < -0.001)
    return dict(band_points=int(band.sum()), inside=int(inside.sum()), worst_cm=float(-100 * sd[np.isfinite(sd)].min()) if np.isfinite(sd).any() else 0.0)


def fit_collar(G, skin: NeckSkin, mode="auto", top_limit=0.08, top_target=0.075, skip_deg=20.0, ramp_deg=40.0, log=print, already=None, max_push=0.025):
    """Returns the new rest positions and a dict of what was done. G: (n,3) garment rest, fit space."""
    G = G.copy(); info = {"mode": mode}
    top0 = collar_top(skin, G); info["top_before_cm"] = round(100 * top0, 1)
    if mode == "keep":
        info["top_after_cm"] = info["top_before_cm"]
        return G, info
    if mode in ("auto", "lower") and top0 > top_limit:
        t, r, a = skin.cyl(G)
        T0 = 0.02; sc_ = (top_target - T0) / (top0 - T0)
        wr = np.clip((skin.radius(t, a) + 0.08 - r) / 0.03, 0, 1)
        dt = np.where(t > T0, (T0 + (t - T0) * sc_) - t, 0.0) * wr
        G = G + np.outer(dt, skin.ax)
        info["lowered_cm"] = round(100 * float(np.abs(dt).max()), 1)
        log("collar: top %.1f cm above neck_01 -> lowered to %.1f cm" % (100 * top0, 100 * collar_top(skin, G)))
    # ring push
    t, r, a = skin.cyl(G)
    SK = skin.radius(t, a)
    cand = (t > -0.01) & (r < SK + 0.08)
    SD = np.full(len(G), np.inf); SD[cand] = skin.sdist(G[cand])
    zone = cand & np.isfinite(SD) & (SD < 0.07)
    NAR = 72
    wf = skin.front_weight(a, skip_deg, ramp_deg)
    wh = np.clip((t + 0.01) / 0.03, 0, 1) * np.clip((0.07 - np.where(np.isfinite(SD), SD, 1.0)) / 0.035, 0, 1)   # fade out, no hard edge
    zi = np.where(zone)[0]; abin = (((a + np.pi) / (2 * np.pi) * NAR).astype(int)) % NAR
    rad = (G - skin.n1) - np.outer(t, skin.ax); rn = rad / np.maximum(np.linalg.norm(rad, axis=1), 1e-9)[:, None]
    tot = np.zeros(NAR) if already is None else np.asarray(already, float).copy()   # a second call keeps the same 2.5 cm budget
    t_start = tot.copy()
    for _ in range(5):
        if len(zi) == 0:
            break
        _t, _r, _a = skin.cyl(G[zi]); hb = np.clip(((_t + 0.02) / 0.005).astype(int), 0, 39); key2 = abin[zi] * 40 + hb
        rmax = np.zeros(NAR * 40); np.maximum.at(rmax, key2, _r)   # same 5 mm bins as the G7 check
        outer = (_r > rmax[key2] - 0.004) & (_t < 0.075)
        sdz = skin.sdist(G[zi]); pz = np.where(np.isfinite(sdz) & outer, np.clip(0.002 - sdz, 0, None), 0.0) * (wf[zi] > 0.01)
        Pb = np.zeros(NAR); np.maximum.at(Pb, abin[zi], pz)
        if Pb.max() < 5e-4:
            break
        ext = np.r_[Pb[-3:], Pb, Pb[:3]]; Pb = np.array([ext[k:k + 7].max() for k in range(NAR)])
        kern = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2); kern /= kern.sum()
        ext = np.r_[Pb[-6:], Pb, Pb[:6]]; Pb = np.convolve(ext, kern, mode="same")[6:-6] * 1.05
        Pb = np.minimum(Pb, np.maximum(max_push - tot, 0))
        G[zi] += rn[zi] * (Pb[abin[zi]] * wh[zi] * wf[zi])[:, None]; tot += Pb
    info["ring_push_max_cm"] = round(100 * float(tot.max()), 1); info["ring_push"] = tot
    info["top_after_cm"] = round(100 * collar_top(skin, G), 1)
    log("collar: ring push up to %.1f cm at %d of %d angles" % (100 * (tot - t_start).max(), int((tot - t_start > 5e-4).sum()), NAR))
    return G, info


def neck_follow_weights(G, skin: NeckSkin, w_idx, w_val, neck_bone: int, amount=0.85, lo=0.02, hi=0.06):
    """Blend up to `amount` neck_01 weight into the collar band, ramping in from `lo` to `hi` above neck_01.
    0.85 from 2 to 6 cm kept the neck inside the Dapper Don collar when nodding; 0.6 from 3 to 8 cm didn't."""
    t, r, a = skin.cyl(G)
    w = amount * np.clip((t - lo) / (hi - lo), 0, 1) * np.clip((skin.radius(t, a) + 0.06 - r) / 0.02, 0, 1)
    WI = w_idx.copy(); WV = w_val.copy().astype(np.float64)
    m = np.where(w > 1e-3)[0]
    for i in m:
        WV[i] *= (1 - w[i])
        slot = np.where(WI[i] == neck_bone)[0]
        if len(slot):
            WV[i, slot[0]] += w[i]
        else:
            k = int(np.argmin(np.where(WI[i] >= 0, WV[i], -1)))  # an empty slot (-1 weight) or the smallest
            if WI[i, k] >= 0:
                k = int(np.argmin(WV[i]))
            WI[i, k] = neck_bone; WV[i, k] = w[i]
        WV[i] /= WV[i].sum()
    return WI, WV.astype(np.float32), int(len(m))


def pose_safe_push(G, skin: NeckSkin, body, w_idx, w_val, poses: dict, cap=0.01, log=print):
    """Push the collar out (at rest) wherever the neck would come through it in any of `poses`.
    One push per angle around the neck (all layers at that angle move together), sized by the deepest point found."""
    from garmentfit.core import qa
    bix = {n: i for i, n in enumerate(body.bones)}
    nb = bix.get("neck_01")
    if nb is None:
        return G, 0.0
    NAR = 72
    t0, r0, a0 = skin.cyl(G)
    band = np.where((t0 > 0.0) & (t0 < 0.10) & (r0 < skin.radius(t0, a0) + 0.06))[0]
    if len(band) == 0:
        return G, 0.0
    need = np.zeros(NAR)
    for pose in poses.values():
        Dm = qa.fk(body, pose)
        G2 = qa.skin(Dm, G[band], w_idx[band], w_val[band]); M = Dm[nb]
        P = (G2 - M[:3, 3]) @ M[:3, :3]
        t2, r2, a2 = skin.cyl(P)
        key = (((a2 + np.pi) / (2 * np.pi) * NAR).astype(int) % NAR) * 40 + np.clip(((t2 + 0.02) / 0.005).astype(int), 0, 39)
        rmax = np.zeros(NAR * 40); np.maximum.at(rmax, key, r2); outer = r2 > rmax[key] - 0.004
        sd = skin.sdist(P)
        d = np.where(outer & np.isfinite(sd), np.clip(0.0015 - sd, 0, None), 0.0)
        ab = (((a0[band] + np.pi) / (2 * np.pi) * NAR).astype(int)) % NAR      # angle at rest (the push is applied at rest)
        np.maximum.at(need, ab, d)
    if need.max() < 2e-4:
        return G, 0.0
    ext = np.r_[need[-2:], need, need[:2]]; need = np.array([ext[k:k + 5].max() for k in range(NAR)])
    need = np.minimum(need, cap)
    ab_all = (((a0 + np.pi) / (2 * np.pi) * NAR).astype(int)) % NAR
    wh = np.clip((t0 + 0.01) / 0.03, 0, 1) * np.clip((skin.radius(t0, a0) + 0.08 - r0) / 0.02, 0, 1)
    rad = (G - skin.n1) - np.outer(t0, skin.ax); rn = rad / np.maximum(np.linalg.norm(rad, axis=1), 1e-9)[:, None]
    G = G + rn * (need[ab_all] * wh)[:, None]
    log("collar: pushed out up to %.1f mm where the neck would come through when the head moves" % (1000 * need.max()))
    return G, float(need.max())
