p = "garmentfit/core/qa.py"; s = open(p, encoding="utf-8").read()
a = '''            P = G2[band]
            Pinv = (P - M[:3, 3]) @ M[:3, :3]          # bring the cloth into the neck's frame instead of moving the skin
            sdv = skin_neck.sdist(Pinv)
            cnt = int((np.isfinite(sdv) & (sdv < -0.001)).sum())'''
b = '''            P = G2[band]
            Pinv = (P - M[:3, 3]) @ M[:3, :3]          # bring the cloth into the neck's frame instead of moving the skin
            # only the outermost cloth layer at each angle and height can show skin; inner layers under it can't
            t2, r2, a2 = skin_neck.cyl(Pinv)
            key = (((a2 + np.pi) / (2 * np.pi) * 72).astype(int) % 72) * 40 + np.clip(((t2 + 0.02) / 0.005).astype(int), 0, 39)
            rmax = np.zeros(72 * 40); np.maximum.at(rmax, key, r2)
            outer = r2 > rmax[key] - 0.004
            sdv = skin_neck.sdist(Pinv[outer])
            cnt = int((np.isfinite(sdv) & (sdv < -0.001)).sum())'''
assert a in s; s = s.replace(a, b); open(p, "w", encoding="utf-8").write(s)
p = "garmentfit/pipeline.py"; s = open(p, encoding="utf-8").read()
a = '''            keep = cleanup.drop_stretched(GR, r["garm_aligned"], F, keep)
            cinfo = {}'''
assert a in s; s = s.replace(a, '''            cinfo = {}''')
a = '''            GR = cleanup.final_collide(GR, body, margin=vopt["margin"], keep_mask=used_v, log=say)
'''
b = '''            GR = cleanup.final_collide(GR, body, margin=vopt["margin"], keep_mask=used_v, log=say)
            n0 = keep.sum(); keep = cleanup.drop_stretched(GR, r["garm_aligned"], F, keep) & ~cleanup.long_edges(GR, F)
            if n0 - keep.sum():
                say("removed %d triangles stretched by the collar/collision steps" % int(n0 - keep.sum()))
'''
assert a in s; s = s.replace(a, b); open(p, "w", encoding="utf-8").write(s); print("ok")
