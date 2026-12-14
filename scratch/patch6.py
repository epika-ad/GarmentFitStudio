p = "garmentfit/core/collar.py"; s = open(p, encoding="utf-8").read()
a = '''        _t, _r, _a = skin.cyl(G[zi]); hb = np.clip(((_t + 0.02) / 0.01).astype(int), 0, 30); key2 = abin[zi] * 31 + hb
        rmax = np.zeros(NAR * 31); np.maximum.at(rmax, key2, _r)'''
b = '''        _t, _r, _a = skin.cyl(G[zi]); hb = np.clip(((_t + 0.02) / 0.005).astype(int), 0, 39); key2 = abin[zi] * 40 + hb
        rmax = np.zeros(NAR * 40); np.maximum.at(rmax, key2, _r)   # same 5 mm bins as the G7 check'''
assert a in s; s = s.replace(a, b); open(p, "w", encoding="utf-8").write(s); print("ok")
