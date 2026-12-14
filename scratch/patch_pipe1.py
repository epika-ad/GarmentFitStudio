p = "garmentfit/pipeline.py"; s = open(p, encoding="utf-8").read()
R = []
R.append(('''        R.options_used = dict(best["opt"], collar=best["collar"], neck_follow=opt.neck_follow, triangles=opt.triangles)
''', '''        R.options_used = dict(best["opt"], collar=best["collar"], neck_follow=opt.neck_follow, triangles=opt.triangles)
        np.savez_compressed(os.path.join(out_dir, "debug_fit.npz"), GR=best["GR"], F=F, keep=best["keep"], TI=best["TI"], TW=best["TW"],
                            uv=uv, aligned=best["r"]["garm_aligned"], removed_by_fit=~best["r"]["tri_keep"])
'''))
R.append(('''    R = Renderer((560, 840))
    R.add(body.verts, body.faces); R.add(GR, F[keep], uv=uv[keep], image=tex)
    if skin is not None:
        R.add(skin.mesh.vertices, skin.mesh.faces)
    save("rest", sheet([R.shot(v) for v in ("front", "side", "back", "threequarter")], label="Rest pose"))
    for pn in ("arms_forward", "sit"):
        Dm = qa.fk(body, qa.POSES[pn])
        R2 = Renderer((560, 840))
        R2.add(qa.skin(Dm, body.verts, body.w_idx, body.w_val), body.faces)
        R2.add(qa.skin(Dm, GR, TI, TW), F[keep], uv=uv[keep], image=tex)
        save(pn, sheet([R2.shot(v) for v in ("front", "threequarter")], label=pn.replace("_", " ").capitalize()))
        R2.clear_items()
    if skin is not None:
        bix = {n: i for i, n in enumerate(body.bones)}
        n1 = body.rest[bix["neck_01"]][:3, 3]; c = n1 + skin.ax * 0.06
        save("neck", sheet([R.shot(v, center=c, half_h=0.14) for v in ("front_left", "front_right", "back")], label="Neck"))
    R.clear_items()
    return out''', '''    R = get_renderer()
    R.clear_items()
    R.add(body.verts, body.faces); R.add(GR, F[keep], uv=uv[keep], image=tex)
    if skin is not None:
        R.add(skin.mesh.vertices, skin.mesh.faces)
    save("rest", sheet([R.shot(v) for v in ("front", "side", "back", "threequarter")], label="Rest pose"))
    if skin is not None:
        bix = {n: i for i, n in enumerate(body.bones)}
        n1 = body.rest[bix["neck_01"]][:3, 3]; c = n1 + skin.ax * 0.06
        save("neck", sheet([R.shot(v, center=c, half_h=0.14) for v in ("front_left", "front_right", "back")], label="Neck"))
    for pn in ("arms_forward", "sit"):
        Dm = qa.fk(body, qa.POSES[pn])
        R.clear_items()
        R.add(qa.skin(Dm, body.verts, body.w_idx, body.w_val), body.faces)
        R.add(qa.skin(Dm, GR, TI, TW), F[keep], uv=uv[keep], image=tex)
        save(pn, sheet([R.shot(v) for v in ("front", "threequarter")], label=pn.replace("_", " ").capitalize()))
    R.clear_items()
    return out


_RENDERER = None


def get_renderer():
    """One OpenGL context per process: a second standalone context leaves the first one's framebuffer unusable."""
    global _RENDERER
    if _RENDERER is None:
        from garmentfit.render.render import Renderer
        _RENDERER = Renderer((560, 840))
    return _RENDERER'''))
for a, b in R:
    assert a in s, a[:50]; s = s.replace(a, b)
open(p, "w", encoding="utf-8").write(s); print("ok")
