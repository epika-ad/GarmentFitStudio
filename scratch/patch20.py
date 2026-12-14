p = "garmentfit/pipeline.py"; s = open(p, encoding="utf-8").read()
old = '''        xs = np.sort(V[idx, 0]); return 1 + int((np.diff(xs) > 0.015 * H).sum())
    legs = sum(parts_fine(f) >= 2 for f in (0.06, 0.10, 0.14, 0.18, 0.22)) >= 2'''
new = '''        xs = np.sort(V[idx, 0]); return 1 + int((np.diff(xs) > 0.015 * H).sum()), float(np.ptp(xs))
    legs = sum((lambda pw: pw[0] == 2 and pw[1] < 0.4 * H)(parts_fine(f)) for f in (0.06, 0.10, 0.14, 0.18, 0.22)) >= 2'''
assert old in s; s = s.replace(old, new)
s = s.replace('''        if len(idx) < 30:
            return 0
        xs = np.sort(V[idx, 0]); return 1 +''', '''        if len(idx) < 30:
            return 0, 0.0
        xs = np.sort(V[idx, 0]); return 1 +''')
old = "    sleeves = upper_w > 1.6 * max(torso_w, 1e-6)\n"
new = old + "    sleeves = sleeves or sum(parts_fine(f)[0] >= 3 for f in (0.3, 0.35, 0.4, 0.45)) >= 2   # sleeves hanging down beside the body\n"
assert old in s; s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
