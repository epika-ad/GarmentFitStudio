import sys, os, json; sys.path.insert(0, ".")
from garmentfit.unreal_bridge import write_import_script
from garmentfit.library import Library
d = os.path.abspath(sys.argv[1]); name = sys.argv[2]; folder = sys.argv[3]; n = os.path.basename(d)
res = dict(out_dir=d, view=[dict(path=os.path.join(d, n + "_body_hidden.fbx"), role="body"),
                            dict(path=os.path.join(d, n + ".fbx"), role="cloth", texture=os.path.join(d, "textures", n + "_D.png"))])
ch = dict(Library().get("Officials (O06)")); ch["ue_folder"] = folder
p, job = write_import_script(res, ch, name)
print(p); print(json.dumps(job, indent=1))
