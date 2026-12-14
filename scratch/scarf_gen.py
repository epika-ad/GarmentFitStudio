"""scarf_gen.py <body fbx> <face fbx> <fit run dir> <out dir> <hijab|wrap> [colour r,g,b]
12 Nov 2026: our own modelled head covering (replaces the Tripo hijab / beige scarf: holes, inverted normals, baked shadows, grey
under-cap on the forehead, tails through the body). Fit space: metres, front = -Y, Z up.

  hijab: covers the crown, ears, neck and shoulders; the face opening runs at the HAIRLINE (eyebrows free) down to under the chin;
         below the head it drapes over the neck / shoulders / the fitted outfit (never through it) with soft folds.
  wrap : a wound turban band around the skull (brow to crown, ears covered at the top), layered ridges, a short tail at the left
         side of the neck resting on the collar / shoulder.

Two-sided closed thin shell (outer + inner layer 2.5 mm apart, stitched at every border) so normals always face the viewer.
Writes <out>/wrap.npz (G, F, uv) for wrap_skin.py / tuck_face.py WRAP=..., and <out>/textures/<name>_D.png (plain linen).
"""
import sys, os, glob, math, numpy as np
sys.path.insert(0, ".")


def smooth2(A, sa, sb, wrap_a=True):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(A, (sa, sb), mode=("wrap" if wrap_a else "nearest", "nearest"))


def linen_texture(path, rgb, n=1024, seed=3):
    import cv2
    rng = np.random.default_rng(seed); base = np.array(rgb[::-1], np.float32) / 255           # BGR
    x = np.arange(n); warp = 0.5 + 0.5 * np.sin(x * 2 * math.pi / 6.0)[None, :]; weft = 0.5 + 0.5 * np.sin(x * 2 * math.pi / 6.0)[:, None]
    weave = 0.5 * (warp + weft); noise = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 1.2)
    slub = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 18)
    L = 1 + 0.035 * (weave - 0.5) + 0.03 * noise / (noise.std() + 1e-6) + 0.025 * slub / (slub.std() + 1e-6)
    img = np.clip(base[None, None, :] * L[..., None], 0, 1)
    os.makedirs(os.path.dirname(path), exist_ok=True); cv2.imencode(".png", (img * 255).astype(np.uint8))[1].tofile(path)
    cv2.imencode(".png", np.full((64, 64), 232, np.uint8))[1].tofile(path.replace("_D.png", "_R.png"))   # matte cloth (roughness 0.9)


if __name__ == "__main__":
    import trimesh
    from garmentfit.io import worker
    bf, ff, run, out, mode = sys.argv[1:6]
    shami = mode == "shami"
    if shami: mode = "hijab"
    HAT = mode if mode in ("plis_small", "plis_big", "shall", "tall", "fez", "beret", "qeleshe", "northwrap") else ""
    plis = mode == "plis" or HAT != ""
    if plis: mode = "wrap"
    # variety (user 12 Nov): dome height, scarf band width, or a truncated-cone body (southern tall qeleshe / fez)
    DOME_H = {"plis_small": 1.0, "plis_big": 1.22, "shall": 1.05, "qeleshe": 1.0, "northwrap": 0.92}.get(HAT, 1.0)
    BAND_W = {"plis_small": 0.0, "shall": 0.105, "tall": 0.0, "fez": 0.0, "beret": 0.0, "qeleshe": 0.0, "northwrap": 0.60}.get(HAT, 0.042)
    CONE = {"tall": (0.175, 0.060), "fez": (0.130, 0.062)}.get(HAT)        # (height above the brim at the back, top radius)
    rgb = tuple(int(v) for v in sys.argv[6].split(",")) if len(sys.argv) > 6 else ((236, 230, 216) if mode in ("hijab", "shami") else (205, 188, 160))
    body = worker.call("load_body", bf); fv, ffc = worker.call("load_face", ff, body)
    bix = {n: i for i, n in enumerate(body.bones)}; J = lambda n: body.rest[bix[n]][:3, 3]
    hj = J("head"); c = hj + np.array([0, 0, 0.06])
    if mode == "wrap":
        # officials share one body but wear their own faces (heads differ by up to 4 cm): place from the face itself
        m_ = (np.abs(fv[:, 0] - fv[:, 0].mean()) < 0.02) & (fv[:, 2] > hj[2] - 0.15); nose = fv[m_][np.argmin(fv[m_, 1])]
        crown = fv[:, 2].max(); hj = np.array([hj[0], hj[1], crown - 0.155]); c = np.array([hj[0], hj[1], crown - 0.095])
        NOSE_Z = nose[2]
    face = trimesh.Trimesh(fv, ffc, process=False)
    cols = [trimesh.Trimesh(body.verts, body.faces, process=False)]
    z = np.load(os.path.join(run, "debug_fit.npz")); cols.append(trimesh.Trimesh(z["GR"], z["F"][z["keep"]], process=False))
    cloth = trimesh.util.concatenate(cols)

    def outer_hit(mesh, O, D, far=0.6):
        """outermost hit along each ray O + t D (cast inward from far outside); 0 where none"""
        st = O + D * far; loc, ri, _ = mesh.ray.intersects_location(st, -D, multiple_hits=False)
        r = np.zeros(len(O)); r[ri] = far - np.linalg.norm(loc - st[ri], axis=1); return r

    # ---------------- head shell r(alpha, beta) ----------------
    NA = 288; al = np.linspace(-math.pi, math.pi, NA, endpoint=False)           # alpha 0 = back (+Y), +-pi = front (-Y)
    BETA_LOW = -35 if mode == "hijab" else (-40 if HAT == "shall" else -22)                                     # hijab down past the jaw; wrap stops at mid-ear
    be = np.radians(np.linspace(90, BETA_LOW, 80))   # starts exactly at the pole (no hole at the crown)
    A, Bt = np.meshgrid(al, be, indexing="ij")
    Dd = np.stack([np.sin(A) * np.cos(Bt), np.cos(A) * np.cos(Bt), np.sin(Bt)], -1).reshape(-1, 3)
    R = outer_hit(face, np.repeat(c[None], len(Dd), 0), Dd).reshape(NA, len(be))
    for j in range(R.shape[1]):                                                  # fill misses from the column neighbours
        m = R[:, j] > 0
        if m.any() and (~m).any():
            R[~m, j] = np.interp(al[~m], al[m], R[m, j], period=2 * math.pi)
    from scipy.ndimage import maximum_filter
    R = maximum_filter(R, size=((3, 3) if HAT == "northwrap" else (5, 5)), mode=("wrap", "nearest"))                 # envelope: ears and the nose bridge stay inside
    R = smooth2(R, 8.0, 4.0) + ((float(os.environ.get("SHAMI_OFF", "0.022")) if shami else 0.010) if mode == "hijab" else (0.006 if HAT == "northwrap" else (0.003 if HAT == "qeleshe" else float(os.environ.get("WRAP_OFF", "0.012")))))
    cap = c + R[..., None] * np.stack([np.sin(A) * np.cos(Bt), np.cos(A) * np.cos(Bt), np.sin(Bt)], -1)
    if mode == "wrap" and not plis:   # wound layers: helical ridges over the band
        t = np.linspace(0, 1, len(be))[None, :]
        rid = 0.007 * np.abs(np.sin(2 * A + 7 * math.pi * t)) ** 0.6 * (0.4 + 0.6 * t) + 0.012 * np.clip((t - 0.80) / 0.20, 0, 1) ** 0.5   # wound bands + rolled bottom edge
        cap = c + (R + 0.012 + rid)[..., None] * np.stack([np.sin(A) * np.cos(Bt), np.cos(A) * np.cos(Bt), np.sin(Bt)], -1)
    if mode == "hijab":
        # cloth falls from the widest part of the head: below it, the horizontal distance from the head axis never shrinks again
        # (the cap used to tuck in under the back of the skull and jump out to the drape: a crease ring and a bun at the nape)
        rel = cap - c; rh = np.linalg.norm(rel[..., :2], axis=-1); jmax = np.argmax(rh, axis=1)
        for i in range(cap.shape[0]):
            m = rh[i, jmax[i]]
            for j in range(jmax[i] + 1, cap.shape[1]):
                m = max(m * 0.997, rh[i, j])                      # tiny taper so it still drapes in a little toward the neck
                if rh[i, j] < m:
                    cap[i, j, :2] = c[:2] + rel[i, j, :2] / (rh[i, j] + 1e-9) * m
        sm = smooth2(np.linalg.norm((cap - c)[..., :2], axis=-1), 3.0, 1.5); d2 = (cap - c)[..., :2]
        cap[..., :2] = c[:2] + d2 / (np.linalg.norm(d2, axis=-1, keepdims=True) + 1e-9) * sm[..., None]
    if plis:
        # exact bottom edge: every column is resampled from the crown down to a smooth target height (brow at the front, the nape
        # at the back) instead of cutting triangles away
        frontish = fv[:, 1] < c[1] - 0.04
        brow0 = NOSE_Z + 0.05
        if HAT == "northwrap":   # wound scarf: just above the brows in front, over the ear tops at the sides, the occiput behind
            side = np.abs(np.sin(al)); fr = np.clip(-np.cos(al), 0, 1); bk = np.clip(np.cos(al), 0, 1)
            z_front = NOSE_Z + float(os.environ.get("NW_FRONT", "0.072")); z_side = NOSE_Z + float(os.environ.get("NW_SIDE", "0.040")); z_back = fv[:, 2].max() - 0.115
            zt = fr ** 2 * z_front + bk ** 2 * z_back + (1 - fr ** 2 - bk ** 2) * z_side
        elif HAT == "qeleshe":   # small cap on the crown (user 12 Nov): brim at the upper hairline in front, well above the ears, high at the back
            crown_z = fv[:, 2].max()
            zt = (NOSE_Z + float(os.environ.get("Q_FRONT", "0.095"))) * (1 - (1 + np.cos(al)) / 2) + (crown_z - float(os.environ.get("Q_BACK", "0.100"))) * ((1 + np.cos(al)) / 2)
        else:
          zt = (brow0 + (0.05 if CONE else 0.03)) * (1 - (1 + np.cos(al)) / 2) + (hj[2] - (0.015 if CONE else (0.060 if HAT == 'shall' else 0.035))) * ((1 + np.cos(al)) / 2)   # cone hats sit higher    # al = 0 back, +-pi front
        NBp = 60; newc = np.zeros((NA, NBp, 3))
        for i in range(NA):
            zc_ = cap[i, :, 2]; jlow = np.argmax(zc_ < zt[i]) if (zc_ < zt[i]).any() else len(zc_) - 1
            seg = cap[i, :jlow + 1]; d_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
            # end exactly on z = zt by linear interpolation on the last step
            if jlow > 0 and zc_[jlow] < zt[i]:
                f_ = (zc_[jlow - 1] - zt[i]) / (zc_[jlow - 1] - zc_[jlow] + 1e-9); seg = seg.copy(); seg[-1] = cap[i, jlow - 1] * (1 - f_) + cap[i, jlow] * f_
                d_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
            tt = np.linspace(0, d_[-1], NBp)
            for k in range(3): newc[i, :, k] = np.interp(tt, d_, seg[:, k])
        cap = newc
        if DOME_H != 1.0:   # stretch the part of the dome above the brim (crown higher / lower), brim stays on the head
            zbrim = cap[:, -1, 2][:, None]; cap[..., 2] = np.where(cap[..., 2] > zbrim + 0.03, zbrim + 0.03 + (cap[..., 2] - zbrim - 0.03) * DOME_H, cap[..., 2])
        if HAT == "qeleshe":
            # felt cap that follows the skull (a kippah, a little bigger and taller): the head shell above the brim, pushed out from the
            # head centre by Q_EXTRA at the top, fading to the snug brim -> round like the head, never a bucket
            ext = float(os.environ.get("Q_EXTRA", "0.026")); zb_ = cap[:, -1:, 2]; zt_ = cap[..., 2].max()
            f = np.clip((cap[..., 2] - zb_) / np.maximum(zt_ - zb_, 1e-3), 0, 1) ** 1.6
            d_ = cap - c; n_ = d_ / (np.linalg.norm(d_, axis=-1, keepdims=True) + 1e-9)
            cap = cap + n_ * (ext * f)[..., None]
            if not os.environ.get("Q_RAW"):
                # 13 Nov (user: "qeleshe is just a cone"): a clean felt cone, not the scalp. Brim = the fitted brim ring (round the
                # head + Q_GAP), sides taper to Q_TOP of the brim radius over Q_H, then a rounded top; the top always clears the crown
                from scipy.ndimage import gaussian_filter1d
                brim = cap[:, -1].copy(); cx, cy = brim[:, 0].mean(), brim[:, 1].mean(); rel = brim[:, :2] - np.array([cx, cy])
                rb = gaussian_filter1d(np.linalg.norm(rel, axis=1), 3, mode='wrap') + float(os.environ.get('Q_GAP', '0.004')); azb = np.arctan2(rel[:, 1], rel[:, 0])
                zb = gaussian_filter1d(brim[:, 2], 3, mode='wrap')
                crown_z = fv[:, 2].max(); H = max(float(os.environ.get('Q_H', '0.085')), crown_z + 0.015 - zb.max()); TOP = float(os.environ.get('Q_TOP', '0.80'))
                ztop = zb.max() + H; nb_ = cap.shape[1]; t = np.linspace(1, 0, nb_)       # row 0 = top, last = brim
                RND = 0.22                                                              # rounded part of the height
                newc = np.zeros_like(cap)
                for i in range(cap.shape[0]):
                    z_side_top = ztop - RND * H
                    zz = np.where(t < 1 - RND, zb[i] + (z_side_top - zb[i]) * t / (1 - RND), 0)
                    rr = np.where(t < 1 - RND, rb[i] * (1 - (1 - TOP) * t / (1 - RND)), 0)
                    tr = np.clip((t - (1 - RND)) / RND, 0, 1); th = tr * np.pi / 2           # quarter circle over the top
                    zz = np.where(t >= 1 - RND, z_side_top + RND * H * np.sin(th), zz); rr = np.where(t >= 1 - RND, rb[i] * TOP * np.cos(th), rr)
                    newc[i, :, 0] = cx + np.cos(azb[i]) * rr; newc[i, :, 1] = cy + np.sin(azb[i]) * rr; newc[i, :, 2] = zz
                cap = newc; print("qeleshe: felt cone, brim r %.3f-%.3f, height %.3f, top r %.3f" % (rb.min(), rb.max(), H, rb.mean() * TOP))
        if HAT == "beret":
            # beret: snug band (2 cm above the brim) then a soft crown that is flattened and pulled out over the band all round,
            # tilted down toward the right ear; a small stalk at the centre of the top
            zb_ = cap[:, -1, 2][:, None]; zband = zb_ + 0.022
            rel_ = cap - c; rh_ = np.linalg.norm(rel_[..., :2], axis=-1); up = np.clip((cap[..., 2] - zband) / 0.05, 0, 1)
            sm_ = up * up * (3 - 2 * up)
            over = 0.040 * np.sin(math.pi * np.clip((cap[..., 2] - zband) / (cap[..., 2].max() - zband[:, :1].mean() + 1e-6), 0, 1)) ** 0.6
            scale_r = (rh_ + over * sm_) / (rh_ + 1e-9)
            cap[..., :2] = c[:2] + rel_[..., :2] * scale_r[..., None]
            # crown: flatten only what lies above the skull top + 1.5 cm (never below the skull)
            ztop0 = cap[..., 2].max(); zflat = ztop0 - 0.012; cap[..., 2] = np.where(cap[..., 2] > zflat, zflat + (cap[..., 2] - zflat) * 0.3, cap[..., 2])
            tilt = math.radians(7); x_ = cap[..., 0] - c[0]; cap[..., 2] = cap[..., 2] - np.sin(tilt) * x_ * sm_
        if CONE:
            # truncated cone: from 3 cm above the brim the wall runs straight to a flat top (radius rt) at brim_back + H; never inside the skull
            Hc, rt = CONE; zb_ = cap[:, -1, :]; ztop = max(zb_[np.argmin(np.abs(al)), 2] + Hc, cap[..., 2].max() + 0.012)   # the top never cuts into the crown
            NBc = 50; newc = np.zeros((NA, NBc, 3)); dh_ = np.stack([np.sin(al), np.cos(al)], 1)
            cols = [cap[i][::-1] for i in range(NA)]
            # one straight wall line per column from the brim to a common circular top; the top radius is raised just enough that
            # no line passes inside the skull (+6 mm) -> no bulge, no crease
            rt_need = rt
            for col in cols:
                z0 = col[0, 2]; r0 = np.linalg.norm(col[0, :2] - c[:2]); zz = col[:, 2]; rs = np.linalg.norm(col[:, :2] - c[:2], axis=1)
                m = zz > z0 + 0.04
                if m.any(): rt_need = max(rt_need, float(np.max(r0 + (rs[m] - 0.004 - r0) * (ztop - z0) / (zz[m] - z0))))
            rt_need = min(rt_need, rt + 0.02)   # the head tuck draws any remaining skull point inside the hat
            for i, col in enumerate(cols):
                z0 = col[0, 2]; r0 = np.linalg.norm(col[0, :2] - c[:2]); zs_ = np.linspace(z0, ztop, 34)
                rr_ = r0 + (rt_need - r0) * (zs_ - z0) / (ztop - z0)
                wall = np.c_[c[0] + dh_[i, 0] * rr_, c[1] + dh_[i, 1] * rr_, zs_]
                topd = np.c_[c[0] + dh_[i, 0] * np.linspace(rt_need, 0, 16), c[1] + dh_[i, 1] * np.linspace(rt_need, 0, 16), np.full(16, ztop)]
                newc[i] = np.vstack([wall, topd])[::-1]
            CONE = (Hc, rt_need); BACK_R0 = np.linalg.norm(cols[int(np.argmin(np.abs(al)))][0, :2] - c[:2]); BACK_Z0 = cols[int(np.argmin(np.abs(al)))][0, 2]
            cap = newc
    grid = cap                                                                   # (NA, NB, 3)
    NB_HEAD = cap.shape[1]

    # ---------------- drape below the head (hijab) ----------------
    if mode == "hijab":
        zs = J("clavicle_l")[2]; zl = grid[:, -1, 2]
        NDZ = 26; front = -np.cos(al)                                            # +1 front, -1 back
        if shami and (os.environ.get("SHAMI_HEM_SIDE") or os.environ.get("SHAMI_HEM_BACK")):   # 14 Nov (W07): puffed sleeves pushed a
            _b = (1 + np.cos(al)) / 2; _b = _b * _b                                                   # 16 cm drape out into wings: shorter at
            z_hem = zs - (float(os.environ.get("SHAMI_HEM_BACK", "0.16")) * _b + float(os.environ.get("SHAMI_HEM_SIDE", "0.16")) * (1 - _b))   # the sides, long at the back
        else:
            z_hem = (zs - 0.16 + 0.02 * np.cos(2 * al)) if shami else (zs - 0.06 - 0.06 * np.clip(np.abs(front), 0, 1))                  # lower at front and back, on the shoulders at the sides
        rows = [grid[:, -1, :]]
        prev = grid[:, -1, :].copy()
        for k in range(1, NDZ + 1):
            tz = k / NDZ; zk = zl + (z_hem - zl) * tz
            dh = np.stack([np.sin(al), np.cos(al), np.zeros(NA)], 1)
            O = np.stack([np.full(NA, c[0]), np.full(NA, c[1]), zk], 1)
            rc = outer_hit(cloth, O, dh, far=0.45)
            if shami:   # ruffles / embroidered collars between the rays: widest hit within +-5 columns
                from scipy.ndimage import maximum_filter1d
                rc = maximum_filter1d(rc, size=11, mode='wrap') + 0.006
            rprev = np.linalg.norm(prev[:, :2] - c[:2], axis=1)
            r = np.maximum(rprev + (0.010 if shami else 0.004) * tz, rc + (0.016 if shami else 0.010))                        # hangs outward only, rests 1 cm off neck / clothes
            r = np.minimum(r, float(os.environ.get("SHAMI_RMAX", "0.26")) if shami else 0.26)
            r = smooth2(np.tile(r[:, None], (1, 3)), 12.0 if shami else 5.0, 0)[:, 1]   # shami: wide smooth drape over puffed sleeves (no shoulder wings)
            if shami: r = np.maximum(r, rc + 0.010)   # but never inside the dress (a smoothed bulge let a puffed sleeve poke out)
            r = r * (1 + (0.06 if shami else 0.035) * tz * np.sin((7 if shami else 9) * al + 1.3))                        # soft folds growing toward the hem
            row = O + dh * r[:, None]; rows.append(row); prev = row
        grid = np.concatenate([grid, np.stack(rows[1:], 1)], 1)

    # ---------------- triangles, face opening ----------------
    na, nb = grid.shape[:2]; V = grid.reshape(-1, 3); idx = lambda i, j: (i % na) * nb + j
    F = []
    for i in range(na):
        for j in range(nb - 1):
            a, b, cc, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1); F += [[a, b, cc], [a, cc, d]]
    F = np.array(F)
    if mode == "hijab":
        # opening: in front of the face, from the hairline (4.5 cm above the brow) to 1.5 cm under the chin, within the cheeks
        frontish = fv[:, 1] < c[1] - 0.04
        brow_z = np.percentile(fv[frontish & (np.abs(fv[:, 0] - c[0]) < 0.03) & (fv[:, 2] > hj[2] + 0.0), 2], 50) if frontish.any() else hj[2] + 0.06
        # chin: the face mesh includes the neck, so take the lowest point that is still near the FRONT surface of the face
        mid = np.abs(fv[:, 0] - c[0]) < 0.025; yfront = fv[mid & (fv[:, 2] > hj[2] - 0.12), 1].min()
        chin_z = fv[mid & (fv[:, 1] < yfront + 0.03) & (fv[:, 2] < hj[2]), 2].min()
        top, bot = brow_z + 0.045, chin_z - 0.015; zc = (top + bot) / 2; hz = (top - bot) / 2; hx = 0.064
        cen = V[F].mean(1)
        if shami:
            # kerchief: open in front of the ears below the hairline arc (face, chin, neck, throat free); the drape only hangs
            # behind (down the back from the nape), the sides end at the shoulders behind the ear line
            # shami (reference photo): loose silk laid over the head from ~4 cm behind the hairline, the sides falling straight down
            # beside the face (in front of the ears) to the chest; face, chin, throat and the front hair free
            yc = fv[(fv[:, 2] > top - 0.01) & (np.abs(fv[:, 0] - c[0]) < 0.03), 1].min() + float(os.environ.get("SHAMI_FRONT", "-0.004"))
            # the cut comes forward lower down (the side panels fall onto the shoulders and chest), but the face and the throat
            # (|x| < w) always stay open
            ycz = lambda z: yc - np.clip((top - 0.03 - z) * 0.9, 0, 0.16)
            wz = lambda z: np.where(z > chin_z - 0.02, 0.088, 0.075)
            cut = (cen[:, 1] < ycz(cen[:, 2])) | ((cen[:, 1] < yc) & (np.abs(cen[:, 0] - c[0]) < wz(cen[:, 2])))
            F = F[~cut]
            # clean edges: border points (not the hem) are put exactly on the cut they belong to
            E_ = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); ue, ce = np.unique(E_, axis=0, return_counts=True)
            bv = np.unique(ue[ce == 1]); V = V.copy(); zmin = V[:, 2].min()
            bv = bv[V[bv, 2] > zmin + 0.015]
            for _ in range(2):
                y_, x_, z_ = V[bv, 1], V[bv, 0], V[bv, 2]
                d_slant = np.abs(y_ - ycz(z_)); d_side = np.abs(np.abs(x_ - c[0]) - wz(z_))
                on_slant = (d_slant < 0.025) & ((d_slant <= d_side) | (y_ >= yc))
                V[bv[on_slant], 1] = ycz(z_[on_slant])
                on_side = ~on_slant & (d_side < 0.025) & (y_ < yc + 0.01)
                V[bv[on_side], 0] = c[0] + np.sign(x_[on_side] - c[0]) * wz(z_[on_side])
            inside = np.zeros(len(F), bool)
        else:
          inside = (cen[:, 1] < c[1] - 0.005) & (((cen[:, 0] - c[0]) / hx) ** 2 + ((cen[:, 2] - zc) / hz) ** 2 < 1)
        F = F[~inside]
        if shami:
            pass
        # smooth edge: vertices on the opening border are moved onto the ellipse (in x, z), and pushed onto the head shell depth
        E_ = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); ue, ce = np.unique(E_, axis=0, return_counts=True)
        bv = np.unique(ue[ce == 1]); bv = bv[(V[bv, 1] < c[1] + 0.01) & (V[bv, 2] > bot - 0.03)]   # the whole face-opening loop (the hem is far lower)
        ex, ez = (V[bv, 0] - c[0]) / hx, (V[bv, 2] - zc) / hz; rn = np.sqrt(ex ** 2 + ez ** 2) + 1e-9
        V = V.copy(); V[bv, 0] = c[0] + ex / rn * hx; V[bv, 2] = zc + ez / rn * hz
    else:
        # wrap: open over the face (below the brow band, in front)
        frontish = fv[:, 1] < c[1] - 0.04
        brow_z = NOSE_Z + 0.05
        # open over the face below a band that runs just above the brows, and below the ears at the front half of the head
        edge = lambda y: np.where(y < c[1] - 0.03, brow_z + 0.025, np.where(y < c[1] + 0.02, brow_z + 0.025 - (y - (c[1] - 0.03)) * 1.6, -9))
        cen = V[F].mean(1); F = F[~(cen[:, 2] < edge(cen[:, 1]))] if not plis else F
        E_ = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); ue, ce = np.unique(E_, axis=0, return_counts=True)
        bv = np.unique(ue[ce == 1]); bv = bv[V[bv, 1] < c[1] - 0.03]; V = V.copy()
        if not plis: V[bv, 2] = edge(V[bv, 1])
    if shami:
        # build the shami as its own sheet: every height row of the ring is resampled from one front edge, round the back, to the
        # other front edge, so the edges are exact curves (cutting triangles out of the ring left stair-steps / spikes)
        NU = 220; rows = []
        for j in range(nb):
            P = grid[:, j, :]; al_ = al                                   # alpha 0 = back, +-pi = front
            cutj = (P[:, 1] < ycz(P[:, 2])) | ((P[:, 1] < yc) & (np.abs(P[:, 0] - c[0]) < wz(P[:, 2])))
            ae = np.abs(al_[cutj]).min() if cutj.any() else math.pi
            rows.append(ae)
        ae = np.array(rows); from scipy.ndimage import gaussian_filter1d
        ae = np.minimum(ae, gaussian_filter1d(ae, 2.0, mode="nearest")); ae = np.where(ae > math.pi - 0.06, math.pi, ae - 0.02)   # closed over the crown
        ae = np.clip(ae, 0.3, math.pi)
        GS = np.zeros((NU, nb, 3))
        for j in range(nb):
            a_s = np.linspace(-ae[j], ae[j], NU)
            ext = np.concatenate([al - 2 * math.pi, al, al + 2 * math.pi]); Pj = np.tile(grid[:, j, :], (3, 1))
            for k in range(3): GS[:, j, k] = np.interp(a_s, ext, Pj[:, k])
            if j < NB_HEAD:   # the front edge hugs the head (no gap to look under): pulled in toward the skin over the last ~25 deg
                w_ = np.clip(1 - (ae[j] - np.abs(a_s)) / 0.45, 0, 1) ** 1.5
                d_ = GS[:, j, :] - c; r_ = np.linalg.norm(d_, axis=1, keepdims=True)
                GS[:, j, :] = c + d_ * (1 - (float(os.environ.get("SHAMI_OFF", "0.022")) - 0.004) * w_[:, None] / np.maximum(r_, 1e-3))
        V = GS.reshape(-1, 3); ix = lambda i, j: i * nb + j
        F = np.array([f for i in range(NU - 1) for j in range(nb - 1) for f in ([ix(i, j), ix(i + 1, j), ix(i + 1, j + 1)], [ix(i, j), ix(i + 1, j + 1), ix(i, j + 1)])])
        print("shami edges: alpha from %.0f deg (crown) to %.0f deg (hem), 0 = back" % (np.degrees(ae[0]), np.degrees(ae[-1])))
    # keep the largest connected piece
    used = np.unique(F); remap = -np.ones(len(V), int); remap[used] = np.arange(len(used)); V = V[used]; F = remap[F]

    # tail for the wrap: a soft strip from behind the left ear down onto the left shoulder, resting on the collar
    if mode == "wrap" and os.environ.get("WRAP_TAIL"):
        e = c + np.array([0.065, 0.03, -0.05]); s_ = J("clavicle_l") + np.array([0.04, 0.03, 0.03]); n_ = 14; w_ = 0.07
        Ts = []
        for k in range(n_ + 1):
            t = k / n_; p = e * (1 - t) + s_ * t
            rc = outer_hit(cloth, np.array([[c[0], c[1], p[2]]]), np.array([[1.0, 0.25, 0]]) / np.linalg.norm([1.0, 0.25, 0]), far=0.45)[0]
            p[0] = max(p[0], c[0] + rc * 0.97 + 0.012)
            Ts.append([p + np.array([0, -w_ / 2 * (1 - 0.3 * t), 0]), p + np.array([0, w_ / 2 * (1 - 0.3 * t), 0])])
        Ts = np.array(Ts).reshape(-1, 3); o = len(V); V = np.vstack([V, Ts])
        F = np.vstack([F, np.array([[o + 2 * k, o + 2 * k + 2, o + 2 * k + 3] for k in range(n_)] + [[o + 2 * k, o + 2 * k + 3, o + 2 * k + 1] for k in range(n_)])])

    band = np.zeros(len(V), bool); sbc = np.zeros(len(V))
    if plis:
        # research (12 Nov): northern men: smooth white felt qeleshe (half egg shell) with a white scarf with thin coloured stripes
        # wound round its base, covering the lower cap and the tops of the ears. Band = the lowest 5.5 cm of each column, rolled
        # outward (half-round profile) with two soft wraps visible.
        angv = np.arctan2(V[:, 0] - c[0], V[:, 1] - c[1]); nbin = 180; bi = ((angv + math.pi) / (2 * math.pi) * nbin).astype(int) % nbin
        zb = np.full(nbin, 9.0); np.minimum.at(zb, bi, V[:, 2]); zb = smooth2(np.tile(zb[:, None], (1, 3)), 3, 0)[:, 1]
        sb = (V[:, 2] - zb[bi]) / max(BAND_W, 1e-6); band = (sb < 1.0) & (BAND_W > 0); sbc = np.clip(sb, 0, 1)
        dh = V[:, :2] - c[:2]; dh /= np.linalg.norm(dh, axis=1, keepdims=True) + 1e-9
        push = ((0.004 + 0.007 * np.sin(math.pi * sbc) + 0.0015 * np.sin(2 * angv + 2 * math.pi * sbc)) if HAT not in ('shall', 'northwrap') else ((0.010 + 0.006 * np.abs(np.sin(math.pi * 2.5 * sbc)) + 0.003 * np.sin(angv + 3 * math.pi * sbc)) if HAT == 'shall' else (0.005 + 0.0065 * np.floor(np.clip(3 * ((V[:, 2] - zb[bi]) / 0.11 + 0.18 * np.sin(angv)), 0, 2.999)) / 2 + 0.002 * np.sin(5 * angv) * np.clip(sbc, 0, 1) + 0.006 * np.clip((0.12 - sbc) / 0.12, 0, 1)))) * band
        V = V.copy(); V[:, :2] += dh * push[:, None]
    if HAT == "fez":
        # black silk tassel: a cord from the centre of the top, over the back edge, hanging 9 cm down the back
        top_c = V[np.argmax(V[:, 2])]; ztop = top_c[2]; rtop = CONE[1]
        wall_y = lambda z: c[1] + rtop + (BACK_R0 - rtop) * (ztop - z) / (ztop - BACK_Z0) + 0.004
        path = [np.array([c[0], c[1], ztop + 0.003]), np.array([c[0], c[1] + rtop * 0.85, ztop + 0.003]), np.array([c[0], c[1] + rtop + 0.004, ztop - 0.008])] +                [np.array([c[0], wall_y(ztop - d), ztop - d]) for d in (0.04, 0.08, 0.12)]
        pts = []; [pts.extend([path[k] * (1 - t) + path[k + 1] * t for t in np.linspace(0, 1, 5, endpoint=False)]) for k in range(len(path) - 1)]; pts.append(path[-1])
        o = len(V); ring = []
        for k, p_ in enumerate(pts):
            w_ = 0.0035 if k < len(pts) - 7 else 0.0035 + 0.011 * (k - (len(pts) - 7)) / 6   # cord, then the fanned tassel
            ring += [p_ + np.array([-w_, 0, 0]), p_ + np.array([w_, 0, 0])]
        V = np.vstack([V, np.array(ring)]); nT = len(pts)
        F = np.vstack([F, np.array([[o + 2 * k, o + 2 * k + 2, o + 2 * k + 3] for k in range(nT - 1)] + [[o + 2 * k, o + 2 * k + 3, o + 2 * k + 1] for k in range(nT - 1)])])
        band = np.r_[band, np.ones(2 * nT, bool)]; sbc = np.r_[sbc if len(sbc) == o else np.zeros(o), np.full(2 * nT, 0.5)]
    # orient outward (away from the head centre / neck axis), compute normals
    def vnorm(V, F):
        n = np.zeros_like(V); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        for k in range(3): np.add.at(n, F[:, k], fn)
        return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    cenf = V[F].mean(1); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    axis_pt = np.c_[np.full(len(cenf), c[0]), np.full(len(cenf), c[1]), np.minimum(cenf[:, 2], c[2])]
    flip = ((cenf - axis_pt) * fn).sum(1) < 0; F[flip] = F[flip][:, [0, 2, 1]]
    N = vnorm(V, F)
    # two-sided shell: inner layer 2.5 mm inside, reversed; borders stitched
    TH = 0.0025; Vi = V - N * TH; n0 = len(V)
    V2 = np.vstack([V, Vi]); F2 = [F, F[:, [0, 2, 1]] + n0]
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); u_, cnt = np.unique(E, axis=0, return_counts=True)
    # directed border edges from the outer faces
    de = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); key = {tuple(e): True for e in u_[cnt == 1]}
    bd = np.array([e for e in de if tuple(sorted(e)) in key])
    if len(bd): F2.append(np.c_[bd[:, 1], bd[:, 0], bd[:, 0] + n0]); F2.append(np.c_[bd[:, 1], bd[:, 0] + n0, bd[:, 1] + n0])
    F2 = np.vstack(F2)
    # UVs: cylindrical around the head axis (u) and height (v), 3 x 3 linen repeats
    ang = np.arctan2(V2[:, 0] - c[0], V2[:, 1] - c[1]); uvv = np.c_[(ang / (2 * math.pi) + 0.5) * 3, (V2[:, 2] - V2[:, 2].min()) * 6]
    if plis:   # v in the middle = plain felt, v near 0.85 = the striped scarf (texture is symmetric top / bottom)
        b2 = np.concatenate([band, band]); sb2 = np.concatenate([sbc, sbc])
        uvv = np.c_[np.where(b2, (ang / (2 * math.pi) + 0.5) * 4, (V2[:, 0] - c[0]) * 3), np.where(b2, 0.76 + 0.2 * sb2, 0.5 + (V2[:, 1] - c[1]) * 1.5)]
    if plis:   # band texture seam at the back (ang 0), and no triangle spanning the seam gets a stretched u
        uvv[:, 0] = np.where(np.concatenate([band, band]), np.mod(ang / (2 * math.pi), 1) * 4, uvv[:, 0])
    uv = uvv[F2].copy()
    span = uv[:, :, 0].max(1) - uv[:, :, 0].min(1); fix = span > 2
    uv[fix, :, 0] = np.where(uv[fix, :, 0] < 2, uv[fix, :, 0] + 4, uv[fix, :, 0])
    os.makedirs(out, exist_ok=True); np.savez(os.path.join(out, "wrap.npz"), G=V2, F=F2, uv=uv)
    name = os.path.basename(os.path.normpath(out)); linen_texture(os.path.join(out, "textures", name + "_D.png"), rgb)
    if HAT == "fez":
        rgb = (150, 22, 26)
    if HAT == "beret":
        rgb = (38, 40, 52)
    if plis:   # felt (middle rows) + striped cloth rows (top and bottom quarters, mirrored)
        import cv2
        tp = os.path.join(out, "textures", name + "_D.png"); img = cv2.imdecode(np.fromfile(tp, np.uint8), 1).astype(np.float32)
        n = img.shape[0]; felt = cv2.GaussianBlur(np.random.default_rng(5).normal(0, 1, img.shape[:2]).astype(np.float32), (0, 0), 3)
        felt_bgr = [float(v) for v in os.environ['FELT'].split(',')][::-1] if os.environ.get('FELT') else None
        img[n // 4: 3 * n // 4] = (np.array(felt_bgr, np.float32) if felt_bgr else (np.array([28, 24, 150], np.float32) if HAT == 'fez' else (np.array([52, 40, 38], np.float32) if HAT == 'beret' else np.array([232, 238, 242], np.float32)))) * (1 + 0.025 * felt[n // 4: 3 * n // 4, :, None] / felt.std())
        cloth = np.array([20, 20, 22] if HAT == 'fez' else ([208, 218, 224] if HAT == 'northwrap' else [224, 232, 238]), np.float32)
        for r0, r1 in ((0, n // 4), (3 * n // 4, n)):
            img[r0:r1] = cloth * (img[r0:r1] / img[r0:r1].mean())
        rows = np.arange(n); f = np.where(rows < n // 2, rows / (n / 4), (n - 1 - rows) / (n / 4))       # 0..1 inside each striped quarter
        for lo, hi, col in (() if HAT == 'fez' else (() if HAT == 'northwrap' else ((0.30, 0.34, (40, 40, 150)), (0.36, 0.38, (30, 30, 30)), (0.62, 0.64, (30, 30, 30)), (0.66, 0.70, (40, 40, 150))))):
            m = (f >= lo) & (f < hi) & ((rows < n // 4) | (rows >= 3 * n // 4)); img[m] = np.array(col, np.float32)
        cv2.imencode(".png", np.clip(img, 0, 255).astype(np.uint8))[1].tofile(tp)
    # quick report: head points uncovered (rays from the head centre that leave without meeting the scarf), clearance to clothes
    tm = trimesh.Trimesh(V2, F2, process=False); head = fv[(fv[:, 2] > hj[2] - 0.04)]
    rel = head - c; rr = np.linalg.norm(rel, axis=1); dirs = rel / rr[:, None]
    opening = (dirs[:, 1] < -0.35) & (head[:, 2] < (top if mode == "hijab" else brow_z + 0.02)) & (head[:, 2] > (bot if mode == "hijab" else -9))
    loc, ri, _ = tm.ray.intersects_location(np.repeat(c[None], len(head), 0), dirs, multiple_hits=False)
    hit = np.zeros(len(head), bool); hit[ri] = True
    print("scarf %s: %d verts %d tris | head points outside the face opening uncovered: %d of %d | watertight-ish border edges: %d"
          % (mode, len(V2), len(F2), int((~hit & ~opening).sum()), int((~opening).sum()), len(bd)))
