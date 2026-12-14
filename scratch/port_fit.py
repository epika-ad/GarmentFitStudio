src = open("../GarmentFit/gf_fit.py", encoding="utf-8").read()
lines = src.split("\n")
start = next(i for i, l in enumerate(lines) if l.startswith("T0 = time.time()"))
body = "\n".join(lines[start:])
old = '''D = np.load(A.inp)
BV, BF, WI, WV = D["body_v"], D["body_f"], D["w_idx"], D["w_val"]
BONES = [str(b) for b in D["bones"]]; PAR = D["parents"]; REST = D["rest"]
GV0, GF = D["garm_v"], D["garm_f"]'''
assert old in body
body = body.replace(old, '''BV, BF, WI, WV = body.verts, body.faces, body.w_idx, body.w_val
BONES = list(body.bones); PAR = body.parents; REST = body.rest
GV0, GF = garm_v, garm_f''')
old = 'def log(*a): print("[%5.1fs]" % (time.time() - T0), *a, flush=True)'
assert old in body
body = body.replace(old, 'def log(*a): _log("[%5.1fs] " % (time.time() - T0) + " ".join(str(x) for x in a))')
i = body.index("np.savez_compressed(A.out")
body = body[:i] + '''return dict(tri_keep=tri_keep, garm_rest=GR, w_idx=TI, w_val=TW, garm_aligned=GV, body_posed=PB, theta=theta,
            pose_bones=list(POSE), align=np.array([S_, TX, TY, TZ, YAW, SXY]), qa=qa, verdict=verdict, sleeve=SLEEVE)
'''
ind = "\n".join(("    " + l) if l.strip() else l for l in body.split("\n"))
head = '''"""Fit a garment onto a rigged body (ported from the GarmentFit prototype gf_fit.py; fitting logic unchanged).

Steps: align (similarity transform from the coverage hint), optional sleeve alignment, slim, optional skeleton pose fit,
robust skin-weight transfer, unpose, smooth collision push, QA in 4 stress poses, web/flap/shoe removal.
"""
import time
from types import SimpleNamespace

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.optimize import least_squares, minimize
from scipy.sparse import coo_matrix, diags, identity
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation as Rot

DEFAULTS = dict(top_at=None, sleeve_tube=0.12, flap=9.0, sleeve_slim=1.0, slim=1.0, sleeve_align=False, arms_only=False,
                cover="neck:ankle", yaw="auto", margin=0.004, posefit="skeleton", nocollide=False, drop_feet=False, influences=6)


def fit(body, garm_v, garm_f, log=print, **opts):
    """body: fbx_read.Body; garm_v/garm_f: garment in fit space. Options as DEFAULTS. Returns a dict (see the end)."""
    A = SimpleNamespace(**{**DEFAULTS, **opts})
    _log = log
'''
open("garmentfit/core/fit.py", "w", encoding="utf-8").write(head + ind + "\n")
print("written")
