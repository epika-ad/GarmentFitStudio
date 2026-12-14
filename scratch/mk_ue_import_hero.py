# mk_ue_import_hero.py <run dir> <asset name> <library character> <ue folder>: 14 Nov hero refit import script (hidden body + outfit
# with no new material - hero_mats.py puts the original materials back), attached to the hero's Blueprint (Body + Outfit).
import sys, os; sys.path.insert(0, ".")
from garmentfit.unreal_bridge import write_import_script
from garmentfit.library import Library
d = os.path.abspath(sys.argv[1]); name = sys.argv[2]; n = os.path.basename(d)
res = dict(out_dir=d, view=[dict(path=os.path.join(d, n + "_body_hidden.fbx"), role="body"), dict(path=os.path.join(d, n + ".fbx"), role="cloth")])
ch = dict(Library().get(sys.argv[3])); ch["ue_folder"] = sys.argv[4]
p, job = write_import_script(res, ch, name, attach=True); print(p, [(i["role"], i["asset"], i.get("component")) for i in job["items"]])
