import sys, os, json, time; sys.path.insert(0, ".")
if __name__ == "__main__":
    from garmentfit.pipeline import run, Options
    from garmentfit.library import Library
    garm, name, extra = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    lib = Library(); f = lib.files(os.environ.get("CHAR", "Officials (O06)"))
    o = Options(slim=1.0, margin_mm=11.0, neck_follow=0.85, auto_retry=False, garment_type="suit"); [setattr(o, k, v) for k, v in extra.items()]
    t = time.time(); r = run(garm, f["body"], os.environ.get("OUTROOT", "output/capehug") + "/" + name, o, face_path=os.environ.get("FACEF") or f["face"], name=name, log=lambda m: print(m, flush=True))
    print("RESULT ok=%s %d/%d %.0fs err=%s" % (r.ok, r.passed, r.total, time.time() - t, r.error))
    for g in r.gates: print("  %s %-4s %-50s %8.3f %s" % ("ok  " if g["ok"] else "FAIL", g["id"], g["name"][:50], g["value"], g["unit"]))
