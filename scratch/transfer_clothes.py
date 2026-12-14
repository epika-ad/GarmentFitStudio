"""Move clothes made for body A (new Ismail) onto body B (old Ismail): same MetaHuman body layout, different shape.
Each clothing point: nearest triangle on A + barycentric + offset along A's normal -> same triangle on B + same offset along B's normal.
Writes FBX skinned to B's skeleton (same weights, bone names remapped)."""
import sys, os, numpy as np
sys.path.insert(0, ".")
from scipy.spatial import cKDTree
from garmentfit.io import worker
from garmentfit.io.fbx_write import write_skinned_garment
from garmentfit.core import qa
import trimesh

def vert_uv(V, F, UV):
    u = np.full((len(V), 2), np.nan); u[F.ravel()] = UV.reshape(-1, 2); return u

if __name__ == "__main__":
    A = worker.call("load_body", sys.argv[1]); B = worker.call("load_body", sys.argv[2]); outd = sys.argv[3]; clothes = sys.argv[4:]
    ua, ub = vert_uv(A.verts, A.faces, A.uv), vert_uv(B.verts, B.faces, B.uv)
    # vertex correspondence A->B by UV, then check with relative position along the body (seams)
    d, m = cKDTree(ub).query(ua); print("uv match: max %.2e" % d.max())
    FB = m[A.faces]                       # A's triangles expressed with B's vertex ids
    NA = qa.mesh_normals(A.verts, A.faces); NB = qa.mesh_normals(B.verts, B.faces)
    tmA = trimesh.Trimesh(A.verts, A.faces, process=False)
    bixB = {n: i for i, n in enumerate(B.bones)}
    os.makedirs(outd, exist_ok=True)
    for cf in clothes:
        C = worker.call("load_body", cf)
        cp, dist, tid = trimesh.proximity.closest_point(tmA, C.verts)
        tri = A.verts[A.faces[tid]]
        bary = trimesh.triangles.points_to_barycentric(tri, cp)
        nA = (NA[A.faces[tid]] * bary[..., None]).sum(1); nA /= np.linalg.norm(nA, axis=1, keepdims=True) + 1e-12
        off = C.verts - cp; dn = (off * nA).sum(1); dt = off - dn[:, None] * nA          # normal and tangential offset
        triB = B.verts[FB[tid]]; pB = (triB * bary[..., None]).sum(1)
        nB = (NB[FB[tid]] * bary[..., None]).sum(1); nB /= np.linalg.norm(nB, axis=1, keepdims=True) + 1e-12
        # local scale between the bodies at that triangle (keeps loose cloth proportional)
        sA = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1); sB = np.linalg.norm(np.cross(triB[:, 1] - triB[:, 0], triB[:, 2] - triB[:, 0]), axis=1)
        k = np.sqrt(np.clip(sB / np.maximum(sA, 1e-12), 0.7, 1.4))
        newV = pB + nB * (dn * k)[:, None] + dt * k[:, None]
        # smooth the per-point move a little so cloth panels stay together
        mv = newV - C.verts; tr = cKDTree(C.verts); nb = tr.query_ball_point(C.verts, 0.04)
        mv = np.array([mv[n].mean(0) for n in nb]); newV = C.verts + mv
        from garmentfit.core.cleanup import final_collide
        newV = final_collide(newV, B, margin=0.004, iters=8, log=lambda *a: None)
        hb = np.array([B.rest[bixB[h]][:3, 3] for h in ("hand_l", "hand_r") if h in bixB])
        near_wrist = np.min(np.linalg.norm(newV[:, None] - hb[None], axis=2), 1) < 0.09     # cuffs: extra room so the wrist can't come through
        newV = final_collide(newV, B, margin=0.011, iters=8, keep_mask=near_wrist, log=lambda *a: None)
        WI = np.array([bixB.get(C.bones[i], 0) if i >= 0 else 0 for i in range(len(C.bones))])[np.maximum(C.w_idx, 0)]
        WI = np.where(C.w_idx >= 0, WI, -1).astype(np.int32)
        name = os.path.splitext(os.path.basename(cf))[0].replace("cl_", "")
        out = os.path.join(outd, name + "_OldIsmail.fbx")
        uv = C.uv if C.uv is not None else np.zeros((len(C.faces), 3, 2), np.float32)
        write_skinned_garment(out, B, newV, C.faces, uv, C.mat, C.material_names, WI, C.w_val, mesh_name="SK_" + name + "_OldIsmail")
        pin = qa.poke(B, newV, WI, C.w_val, {})
        print("%s: %d points, moved median %.1f mm max %.1f mm, inside old body at rest %d -> %s" % (name, len(newV), 1000 * np.median(np.linalg.norm(mv, axis=1)), 1000 * np.linalg.norm(mv, axis=1).max(), pin, out))
