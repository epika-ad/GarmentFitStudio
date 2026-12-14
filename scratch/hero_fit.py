# hero_fit.py <garment fbx> <body fbx> <face fbx> <out dir> <name> [options json]
# 14 Nov: keep-shape refit of the heroes' own outfits (Luigj, Isa, Dom) - the officials' method (uniform scale + place,
# sleeves turned rigidly, collar follows the neck skin, hidden body). Facing is fixed to the front (yaw 0).
import sys, os, json, time
sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.pipeline import run, Options
    garm, body, face, out, name = sys.argv[1:6]
    extra = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
    o = Options(slim=1.0, margin_mm=11.0, neck_follow=0.85, auto_retry=False, garment_type="auto")
    o.keep_shape = True; o.shoes = "yes"
    for k, v in extra.items():
        setattr(o, k, v)
    t = time.time()
    r = run(garm, body, out, o, face_path=face, name=name, log=lambda m: print(m, flush=True))
    print("RESULT ok=%s %d/%d %.0fs err=%s" % (r.ok, r.passed, r.total, time.time() - t, r.error))
    for g in r.gates:
        print("  %s %-4s %-50s %8.3f %s" % ("ok  " if g["ok"] else "FAIL", g["id"], g["name"][:50], g["value"], g["unit"]))
