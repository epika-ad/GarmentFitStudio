p = "garmentfit/pipeline.py"; s = open(p, encoding="utf-8").read()
R = []
R.append(('''        variants = [base]
        if opt.auto_retry:
            variants += [dict(base, posefit="skeleton"), dict(base, margin=base["margin"] + 0.003), dict(base, slim=1.0, posefit="skeleton")]''',
'''        variants = [base]
        if opt.auto_retry:
            variants += [dict(base, margin=base["margin"] + 0.003), dict(base, posefit="skeleton")]'''))
R.append(('''            cinfo = {}
            if skin is not None:''', '''            keep = cleanup.drop_stretched(GR, r["garm_aligned"], F, keep)
            cinfo = {}
            if skin is not None:'''))
R.append(('''            Fk = F[keep]
            gates = qa.run_gates(''', '''            used_v = np.zeros(len(GR), bool); used_v[F[keep].ravel()] = True
            GR = cleanup.final_collide(GR, body, margin=vopt["margin"], keep_mask=used_v, log=say)
            Fk = F[keep]
            gates = qa.run_gates('''))
R.append(('''            if score == len(gates):
                break''', '''            if score == len(gates):
                break
            # only a body-fit problem (G1-G6) is worth another fit; collar and weight gates don't change with these settings
            if all(gt["ok"] for gt in gates if gt["id"] in ("G1", "G2", "G3", "G4", "G5", "G6")):
                break'''))
for a, b in R:
    assert a in s, a[:50]; s = s.replace(a, b)
open(p, "w", encoding="utf-8").write(s); print("ok")
