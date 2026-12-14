# mk_ue_import_char.py <run dir> <asset name> <library character>: import script that also attaches the outfit to the character's Blueprint
import sys, os, json; sys.path.insert(0, ".")
from garmentfit.unreal_bridge import write_import_script
from garmentfit.library import Library
d = os.path.abspath(sys.argv[1]); name = sys.argv[2]; n = os.path.basename(d)
res = dict(out_dir=d, view=[dict(path=os.path.join(d, n + "_body_hidden.fbx"), role="body"),
                            dict(path=os.path.join(d, n + ".fbx"), role="cloth", texture=os.path.join(d, "textures", n + "_D.png"))])
p, job = write_import_script(res, dict(Library().get(sys.argv[3])), name, attach=True); print(p)
