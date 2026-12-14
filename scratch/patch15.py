p = "garmentfit/pipeline.py"; s = open(p, encoding="utf-8").read()
a = '''    R = get_renderer()
    R.clear_items()
    R.add(body.verts, body.faces); R.add(GR, F[keep], uv=uv[keep], image=tex)'''
b = '''    R = get_renderer()
    R.clear_items()
    bfaces = body.faces
    if "body_feet_hidden" in textures:   # show the body the user will use with these shoes
        bix = {n: i for i, n in enumerate(body.bones)}
        fb = [bix[n] for n in ("foot_l", "ball_l", "foot_r", "ball_r") if n in bix]
        fdom = (np.isin(body.w_idx, fb) * body.w_val).sum(1)
        bfaces = body.faces[~(fdom[body.faces] > 0.5).all(1)]
    R.add(body.verts, bfaces); R.add(GR, F[keep], uv=uv[keep], image=tex)'''
assert a in s; s = s.replace(a, b)
a = '''        R.add(qa.skin(Dm, body.verts, body.w_idx, body.w_val), body.faces)'''
assert a in s; s = s.replace(a, '''        R.add(qa.skin(Dm, body.verts, body.w_idx, body.w_val), bfaces)''')
open(p, "w", encoding="utf-8").write(s); print("ok")
