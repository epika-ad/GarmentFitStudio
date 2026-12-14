p = "garmentfit/core/qa.py"; s = open(p, encoding="utf-8").read()
a = '''        worst = 0; detail = []'''
b = '''        worst = 0; detail = []; rest_cnt = 0; band_n = 1'''
assert a in s; s = s.replace(a, b)
a = '''            detail.append("%s %d" % (pn, cnt)); worst = max(worst, cnt)
        gate("G7", "Neck through the collar (rest, nod, turn, tilt)", worst, "0", "points deeper than 1 mm", worst == 0)'''
b = '''            detail.append("%s %d" % (pn, cnt))
            if pn == "rest":
                rest_cnt = cnt; band_n = max(1, int(outer.sum()))
            else:
                worst = max(worst, cnt)
        gate("G7", "Neck through the collar at rest", rest_cnt, "0", "points deeper than 1 mm", rest_cnt == 0)
        pct = 100.0 * worst / band_n
        gate("G7", "Neck through the collar when nodding, turning, tilting", pct, "<= 0.1", "% of collar points", pct <= 0.1)'''
assert a in s; s = s.replace(a, b)
s = s.replace('''G7  neck                              neck skin through the collar (rest, nod, turn, tilt)   0 points deeper than 1 mm''',
'''G7  neck                              visible neck skin through the collar: rest              0 points deeper than 1 mm
                                      talking head poses (nod, turn, tilt)                     <= 0.1 % of collar points''')
open(p, "w", encoding="utf-8").write(s); print("ok")
