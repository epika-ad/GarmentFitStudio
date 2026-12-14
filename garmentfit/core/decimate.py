"""Reduce a garment to a triangle budget, keeping its UVs and material slots.

AI meshes come with 300k-2.5M triangles. The fit needs about 80k (40k left a hole in the Dapper Don chest: one large
flat triangle cut through the chest curve).

1. split the surface along its UV seams (a vertex per position + UV), so every UV island is its own patch;
2. quadric-error simplification (pyfqmr, MIT) with island borders kept fixed, so seams don't move and islands never mix;
3. each new vertex takes its UV from the closest point on the original triangles of its own island;
4. the islands are welded back together by position for the fit (UVs stay per triangle corner).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def weld(V: np.ndarray, F: np.ndarray, tol: float = 1e-6):
    key = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    return V[first], inv[F], inv


def split_by_uv(V, F, uv):
    """One vertex per (position index, UV); returns Vs, Fs, UVs (per vertex), src (original position index)."""
    q = np.round(uv.reshape(-1, 2) * 2 ** 20).astype(np.int64)
    key = np.column_stack([F.reshape(-1), q])
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    src = F.reshape(-1)[first]
    return V[src], inv.reshape(-1, 3), uv.reshape(-1, 2)[first], src


def components(n, F):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return connected_components(A, directed=False)[1]


def _closest_uv(P, lab, V, F, uv, tri_lab, k=12):
    """UV at the closest point of each P on the original triangles with the same island label."""
    import trimesh
    cen = V[F].mean(1)
    tree = cKDTree(cen)
    kk = min(k, len(F))
    _, cand = tree.query(P, kk)
    cand = cand.reshape(len(P), kk)
    best_d = np.full(len(P), np.inf); best = np.zeros((len(P), 2))
    for j in range(kk):
        ti = cand[:, j]
        ok = tri_lab[ti] == lab
        if not ok.any():
            continue
        tri = V[F[ti[ok]]]
        cp = trimesh.triangles.closest_point(tri, P[ok])
        bc = trimesh.triangles.points_to_barycentric(tri, cp)
        bc = np.clip(bc, 0, 1); bc /= bc.sum(1, keepdims=True)
        d = np.linalg.norm(cp - P[ok], axis=1)
        u = np.einsum("nk,nkd->nd", bc, uv[ti[ok]].astype(np.float64))
        idx = np.where(ok)[0]
        better = d < best_d[idx]
        best_d[idx[better]] = d[better]; best[idx[better]] = u[better]
    # points whose island had no candidate among the nearest triangles: search that island alone
    miss = ~np.isfinite(best_d)
    for i in np.where(miss)[0]:
        m = np.where(tri_lab == lab[i])[0]
        if len(m) == 0:
            continue
        tri = V[F[m]]
        cp = trimesh.triangles.closest_point(tri, P[i:i + 1].repeat(len(m), 0))
        j = np.argmin(np.linalg.norm(cp - P[i], axis=1))
        bc = trimesh.triangles.points_to_barycentric(tri[j:j + 1], cp[j:j + 1])[0]
        best[i] = bc @ uv[m[j]]
    return best


def decimate(V, F, uv, mat, budget: int, log=print):
    """Returns V2 (welded positions), F2, uv2 (m,3,2), mat2. Unchanged if already within the budget."""
    if len(F) <= budget:
        return V, F, uv, mat
    import pyfqmr
    Vs, Fs, UVs, _ = split_by_uv(V, F, uv)
    lab_v = components(len(Vs), Fs)
    tri_lab = lab_v[Fs[:, 0]]
    s = pyfqmr.Simplify()
    s.setMesh(Vs.astype(np.float64), Fs.astype(np.int32))
    s.simplify_mesh(target_count=int(budget), aggressiveness=5, preserve_border=True, verbose=False)
    V2, F2, _ = s.getMesh()
    V2 = np.asarray(V2, np.float64); F2 = np.asarray(F2, np.int64)
    # island of each new vertex: islands stay separate patches, so match each new patch to the original island it overlaps
    lab2 = components(len(V2), F2)
    _, nearv = cKDTree(Vs).query(V2)
    lab_new = lab_v[nearv]
    # one island per new patch (majority vote), so a patch never mixes islands
    for c in np.unique(lab2):
        m = lab2 == c
        vals, cnt = np.unique(lab_new[m], return_counts=True)
        lab_new[m] = vals[np.argmax(cnt)]
    uvv = _closest_uv(V2, lab_new, Vs, Fs, UVs[Fs], tri_lab)
    uv2 = uvv[F2].astype(np.float32)
    # material: of the original triangle nearest each new triangle's centre
    _, near = cKDTree(V[F].mean(1)).query(V2[F2].mean(1))
    # weld back by position (seam vertices were kept fixed, so they coincide exactly)
    Vw, Fw, _ = weld(V2, F2)
    log("decimate: %d -> %d triangles (%d -> %d vertices, %d UV islands)" % (len(F), len(Fw), len(V), len(Vw), len(np.unique(tri_lab))))
    return Vw, Fw, uv2, mat[near]
