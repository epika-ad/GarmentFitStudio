import sys
sys.path.insert(0, ".")
from garmentfit.io import worker
exec(open("scratch/cc_to_mh_outfit.py").read().split("def rot_between")[0].split("from garmentfit.core.cleanup import final_collide")[1])
if __name__ == "__main__":
    for who in ("isa", "luigj"):
        cc = worker.call("load_body", "C:/Users/user/Documents/CharacterFix/work/mh_%s/%s.fbx" % (who, who))
        missing = sorted({x for a, b, c, d in PAIRS for x in (a, b) if x not in cc.bones})
        bi = {n: i for i, n in enumerate(cc.bones)}
        par = cc.bones[cc.parents[bi["CC_Base_L_ForearmTwist01"]]] if "CC_Base_L_ForearmTwist01" in bi else None
        print(who, "missing CC bones:", missing, "| ForearmTwist01 parent:", par)
