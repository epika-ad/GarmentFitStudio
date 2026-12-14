import sys
sys.path.insert(0, ".")
from garmentfit.pipeline import Options, run
if __name__ == "__main__":
    W = "C:/Users/user/Documents/CharacterFix/work/mh_isa/"
    for m in (4.0,):
        r = run(W + "isa_clothes.fbx", W + "mh_body.fbx", W + "fit_tight", Options(garment_type="suit", cover="neck:floor", margin_mm=m, collar="keep", shoes="yes", legs="yes", hide_body=False), face_path=W + "mh_face.fbx", name="isa_outfit", log=lambda x: None)
        print("margin", m, "| %d of %d gates" % (r.passed, r.total), [(g["id"], round(g["value"], 3)) for g in r.gates if not g["ok"]], r.error or "")
