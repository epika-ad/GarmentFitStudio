p = "garmentfit/pipeline.py"; s = open(p, encoding="utf-8").read()
a = '''            Fk = F[keep]
            gates = qa.run_gates('''
b = '''            if skin is not None and opt.collar != "keep" and opt.neck_follow > 0:
                for _ in range(2):
                    GR, pushed = collar_mod.pose_safe_push(GR, skin, body, TI, TW, qa.HEAD_POSES, log=say)
                    if pushed < 2e-4:
                        break
            Fk = F[keep]
            gates = qa.run_gates('''
assert a in s; s = s.replace(a, b); open(p, "w", encoding="utf-8").write(s); print("ok")
