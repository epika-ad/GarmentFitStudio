p = "garmentfit/pipeline.py"; s = open(p, encoding="utf-8").read()
old = "    legs = slice_parts(0.12)[0] >= 2                       # two trouser legs (or legs under a short skirt)\n"
new = '''    def parts_fine(fr):
        z = z0 + fr * H; idx = np.where(np.abs(V[:, 2] - z) < 0.01 * H)[0]
        if len(idx) < 30:
            return 0
        xs = np.sort(V[idx, 0]); return 1 + int((np.diff(xs) > 0.015 * H).sum())
    legs = sum(parts_fine(f) >= 2 for f in (0.06, 0.10, 0.14, 0.18, 0.22)) >= 2   # two trouser legs (or legs under a short skirt)
    # a head on top (full character): a run of narrow, round slices down from the top
    head_z, run = None, 0
    for fr in np.arange(0.97, 0.70, -0.02):
        m = np.abs(V[:, 2] - (z0 + fr * H)) < 0.01 * H
        if m.sum() < 6:
            break
        w, dp = np.ptp(V[m, 0]), np.ptp(V[m, 1])
        if w <= 0.17 * H and dp >= 0.7 * w:
            run += 1; head_z = z0 + (fr - 0.01) * H
        else:
            break
    if run < 5:
        head_z = None
'''
assert old in s; s = s.replace(old, new)
old2 = "    return dict(type=gtype, legs=bool(legs), sleeves=bool(sleeves), shoes=bool(shoes), aspect=round(float(ratio), 2))"
new2 = '''    if head_z is not None and gtype != "accessory":
        gtype = "full_character"
    return dict(type=gtype, legs=bool(legs), sleeves=bool(sleeves), shoes=bool(shoes), aspect=round(float(ratio), 2),
                head_z=None if head_z is None else float(head_z))'''
assert old2 in s; s = s.replace(old2, new2)
old3 = '''        if g.was_skinned and opt.garment_type == "auto":
            det["type"] = "full_character"
'''
new3 = '''        if det.get("head_z") is not None:
            # full character: cut the head off at the neck; hands and bare skin are removed after the fit
            keep_t = V[F].mean(1)[:, 2] < det["head_z"]
            F = F[keep_t]; uv = uv[keep_t]; mat = mat[keep_t]
            used = np.unique(F); remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
            V = V[used]; F = remap[F]
            say("full character: head removed above the neck (%d triangles kept)" % len(F))
'''
assert old3 in s; s = s.replace(old3, new3)
old4 = '"full_character": "jaw:floor" if shoes else "jaw:ankle",'
new4 = '"full_character": "neck:floor",'
assert old4 in s; s = s.replace(old4, new4)
open(p, "w", encoding="utf-8").write(s)
