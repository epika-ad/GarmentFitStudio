import sys, os, glob, json, time
sys.path.insert(0, ".")
from garmentfit.pipeline import run, Options
MALE = "../GarmentFit/work/target_body.fbx"; FEMALE = "../GarmentFit/work/celeste_body.fbx"
FACE = "C:/Users/user/Documents/CharacterFix/work/collars/face_O06.fbx"
def garment_file(gid):
    d = glob.glob("testdata/unpacked/%s*" % gid)[0]
    fbx = [f for f in glob.glob(d + "/**/*.fbx", recursive=True) if "Merged_Animations" not in f]
    fbx.sort(key=lambda f: ("Animation" in f, "Character_output" not in f, len(f)))
    return d, fbx[0]
if __name__ == "__main__":
    ids = sys.argv[1:] or ["G%02d" % i for i in range(1, 13)]
    summary = {}
    for gid in ids:
        d, f = garment_file(gid)
        name = os.path.basename(d)
        body, face = (FEMALE, None) if gid == "G01" else (MALE, FACE)
        t = time.time()
        r = run(f, body, "testruns/" + name, Options(), face_path=face, name=name, log=lambda m: None)
        summary[name] = dict(ok=r.ok, passed=r.passed, total=r.total, s=round(time.time() - t), err=r.error[:200], detected=r.detected,
                             fails=[(g["id"], g["name"], round(g["value"], 3)) for g in r.gates if not g["ok"]])
        print(name, summary[name], flush=True)
    json.dump(summary, open("testruns/summary_%s.json" % "_".join(ids) if len(ids) < 12 else "testruns/summary.json", "w"), indent=1)
