p = "garmentfit/core/qa.py"; s = open(p, encoding="utf-8").read()
a = '''    m = sel & (body.verts[:, 2] > z0 + 0.03) & (body.verts[:, 2] < z1 - 0.03)
    if "arms" in parts:'''
b = '''    m = sel & (body.verts[:, 2] > z0 + 0.03) & (body.verts[:, 2] < z1 - 0.03)
    if "legs" in parts:  # ankles and heels meet the shoe; trouser hems end above them by design
        bix = {n: i for i, n in enumerate(body.bones)}
        if "foot_l" in bix:
            m &= body.verts[:, 2] > body.rest[bix["foot_l"]][2, 3] + 0.06
    if "arms" in parts:'''
assert a in s; s = s.replace(a, b); open(p, "w", encoding="utf-8").write(s); print("ok")
