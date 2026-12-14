"""Move a Character Creator outfit onto a MetaHuman body without reshaping it. Thin command-line wrapper around
garmentfit.ops.transfer (the app's "CC outfit" tool); the original script is cc_to_mh_outfit_v1.py.
usage: cc_to_mh_outfit.py <cc.fbx> <mh_body.fbx> <out.fbx> <skin materials,...> <cloth materials,...> [extra_offset_mm]
env: BONE_ONLY TORSO_RIGID NECK_RIGID NO_COLLIDE COLLIDE_EXTRA=<face.fbx> POKE_PUSH ARM_TUBES SEAM_WELD_CM CC_JOINT_FIX=<bones> LAYERS=<inner..outer>"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if __name__ == "__main__":
    from garmentfit.ops.transfer import transfer
    E = os.environ.get
    a = sys.argv
    transfer(a[1], a[2], a[3], a[4].split(","), a[5].split(","), extra_mm=float(a[6]) if len(a) > 6 else 0.0,
             bone_only=bool(E("BONE_ONLY")), torso_rigid=bool(E("TORSO_RIGID")), neck_rigid=bool(E("NECK_RIGID")), no_collide=bool(E("NO_COLLIDE")),
             collide_face=E("COLLIDE_EXTRA") or None, poke_push=bool(E("POKE_PUSH")), arm_tubes=bool(E("ARM_TUBES")),
             seam_weld_cm=float(E("SEAM_WELD_CM") or 0), cc_joint_fix=E("CC_JOINT_FIX") or None,
             layers=[x for x in (E("LAYERS") or "").split(",") if x], log=print)
