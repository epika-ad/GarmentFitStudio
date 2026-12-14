import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.io import worker
    for cc, body in [("../Handover_2026-11-10/work/mh_luigj/luigj.fbx", "input/heroes/Luigj_body.fbx"), ("../Handover_2026-11-10/work/mh_isa/isa.fbx", "input/heroes/Isa_body.fbx")]:
        try:
            c = worker.call("load_body", cc)
            names = [b for b in c.bones if any(k in b.lower() for k in ("neck", "head", "spine", "clavicle"))]
            print(cc.split("/")[-1], "height %.3f" % c.verts[:, 2].max(), [(n, round(float(c.rest[c.bones.index(n)][2, 3]), 3)) for n in names])
        except Exception as e: print(cc, "ERR", str(e)[:200])
        b = worker.call("load_body", body); bi = b.bones.index
        print(body.split("/")[-1], "height %.3f" % b.verts[:, 2].max(), [(n, round(float(b.rest[bi(n)][2, 3]), 3)) for n in ("spine_05", "neck_01", "neck_02", "head")])
