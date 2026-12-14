p = "garmentfit/pipeline.py"; s = open(p, encoding="utf-8").read()
a = '''            GR = cleanup.final_collide(GR, body, margin=vopt["margin"], keep_mask=used_v, log=say)
'''
b = '''            GR = cleanup.final_collide(GR, body, margin=vopt["margin"], keep_mask=used_v, log=say)
            if skin is not None and opt.collar != "keep":
                GR, _ = collar_mod.fit_collar(GR, skin, mode="push", log=say)   # the body push can nudge collar points back into the neck
'''
assert a in s; s = s.replace(a, b); open(p, "w", encoding="utf-8").write(s); print("ok")
