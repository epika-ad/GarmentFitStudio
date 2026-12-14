p = "garmentfit/pipeline.py"; s = open(p, encoding="utf-8").read()
a = s[s.index("    legs = slice_parts(0.12)[0] >= 2 and slice_parts(0.25)[0] >= 2"):s.index("    return dict(type=gtype, legs=bool(legs)")]
b = '''    legs = slice_parts(0.12)[0] >= 2                       # two trouser legs (or legs under a short skirt)
    p_mid, w_mid = slice_parts(0.12)
    ratio = H / max(W, 1e-6)
    widths = [slice_parts(f)[1] for f in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    upper_w = max(slice_parts(f)[1] for f in (0.6, 0.7, 0.8)) if H > 0 else 0
    torso_w = slice_parts(0.5)[1]
    sleeves = upper_w > 1.6 * max(torso_w, 1e-6)
    def depth(fr):
        z = z0 + fr * H; m = np.abs(V[:, 2] - z) < 0.02 * H
        return np.ptp(V[m, 1]) if m.sum() > 20 else 0.0
    shoes = legs and depth(0.02) > 1.4 * max(depth(0.15), 1e-6)
    accessory = ratio > 3.0 and max(widths) < 0.3 * H     # a tie, scarf or belt on its own
    if accessory:
        gtype = "accessory"
    elif legs:
        gtype = "suit" if sleeves or ratio > 1.3 else "trousers"
        if not sleeves and slice_parts(0.85)[1] < 1.2 * torso_w and ratio > 1.8:
            gtype = "trousers"
    elif ratio > 1.25 and w_mid > 0.9 * torso_w:
        gtype = "dress"
    else:
        gtype = "top"
'''
s = s.replace(a, b)
a = '''        det["type_used"] = gtype'''
b = '''        det["type_used"] = gtype
        if gtype == "accessory":
            raise InputError("This looks like an accessory on its own (a tie, scarf or belt). GarmentFit Studio 1.0 fits clothing that "
                             "wraps the body: shirts, suits, dresses, coats, trousers, folk costumes. Download the accessory together with "
                             "the outfit it belongs to, or choose a garment type by hand.")'''
assert a in s; s = s.replace(a, b)
open(p, "w", encoding="utf-8").write(s); print("ok")
