p = "garmentfit/pipeline.py"; s = open(p, encoding="utf-8").read()
blk = '''            n0 = keep.sum(); keep = cleanup.drop_stretched(GR, r["garm_aligned"], F, keep) & ~cleanup.long_edges(GR, F)
            if n0 - keep.sum():
                say("removed %d triangles stretched by the collar/collision steps" % int(n0 - keep.sum()))
'''
assert blk in s; s = s.replace(blk, "")
a = '''                    if pushed < 2e-4:
                        break
'''
assert a in s; s = s.replace(a, a + blk)
open(p, "w", encoding="utf-8").write(s); print("ok")
