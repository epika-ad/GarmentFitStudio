"""Hidden body for a MetaHuman wearing outfit FBX files (on its skeleton). Thin wrapper around garmentfit.ops.mask (the app's
"Hidden body" tool); the original script is mh_mask_v1.py.
usage: mh_mask.py <body.fbx> <outfit.fbx>[,<more.fbx>] <out.fbx>     env: MASK_RAY_CM MASK_BELOW_CM MASK_GROW_CM"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if __name__ == "__main__":
    from garmentfit.ops.mask import hidden_body, write_hidden
    E = os.environ.get
    b, hid, _, info = hidden_body(sys.argv[1], sys.argv[2].split(","), ray_cm=float(E("MASK_RAY_CM") or 0), below_cm=float(E("MASK_BELOW_CM") or 0),
                                  grow_cm=float(E("MASK_GROW_CM") or 0), log=print)
    write_hidden(b, hid, sys.argv[3], log=print)
    print("hidden %d of %d body triangles -> %s" % (hid.sum(), len(hid), sys.argv[3]))
