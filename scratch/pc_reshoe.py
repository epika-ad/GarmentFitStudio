"""Replace the shoes of a GarmentFit result with rigid, foot-fitted shoes. Thin wrapper around garmentfit.ops.shoes (the app's
"Rigid shoes" tool); the original script is pc_reshoe_v1.py.
usage: pc_reshoe.py <run dir with debug_fit.npz> <body.fbx> <out cloth.fbx> <out shoes.fbx> <material name> [collar_cm=7]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if __name__ == "__main__":
    from garmentfit.ops.shoes import reshoe
    a = sys.argv
    reshoe(a[1], a[2], a[3], a[4], collar_cm=float(a[6]) if len(a) > 6 else 7.0, material=a[5], log=print)
