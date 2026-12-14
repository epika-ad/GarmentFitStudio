p = "garmentfit/pipeline.py"; s = open(p, encoding="utf-8").read()
a = '''                GR = cleanup.fit_shoes(GR, F, TI, TW, body, keep, log=say)'''
b = '''                GR = cleanup.fit_shoes(GR, F, TI, TW, body, keep, log=say)
                GR = cleanup.cover_feet(GR, F, keep, TI, TW, body, log=say)'''
assert a in s; s = s.replace(a, b); open(p, "w", encoding="utf-8").write(s); print("ok")
