import sys
sys.path.insert(0, ".")
from garmentfit.pipeline import Options, run
if __name__ == "__main__":
    for who in sys.argv[1:]:
        W = "C:/Users/user/Documents/CharacterFix/work/mh_%s/" % who
        r = run(W + "%s_clothes.fbx" % who, W + "mh_body.fbx", W + "fit", Options(garment_type="suit", cover="neck:floor", hide_body=True, shoes="yes", legs="yes", collar="keep", slim=1.0), face_path=W + "mh_face.fbx", name="%s_outfit" % who, log=lambda m: None)
        print(who, "error:", r.error or "-", "| %d of %d gates, %.0f s" % (r.passed, r.total, r.seconds), "| fails:", [(g["id"], round(g["value"], 3)) for g in r.gates if not g["ok"]], "| fbx", r.fbx, flush=True)
