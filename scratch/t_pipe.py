import sys, time
sys.path.insert(0, ".")
from garmentfit.pipeline import run, Options
if __name__ == "__main__":
    t = time.time()
    r = run("testdata/unpacked/G03_dapper_don/Meshy_AI_The_Dapper_Don_20261109_texture_fbx/Meshy_AI_The_Dapper_Don_20261109_texture.fbx",
            "../GarmentFit/work/target_body.fbx", "scratch/run_G03", Options(), face_path="C:/Users/user/Documents/CharacterFix/work/collars/face_O06.fbx",
            name="G03_dapper_don", log=lambda m: print(m, flush=True) if not m.startswith("[") or "QA" in m or "align" in m else None)
    print("RESULT ok", r.ok, r.passed, "/", r.total, "error", r.error, "%.0fs" % (time.time() - t))
    for g in r.gates: print("  ", g["id"], "%-50s %8.3f %-18s %s" % (g["name"], g["value"], g["unit"], "ok" if g["ok"] else "FAIL"))
