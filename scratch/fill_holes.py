"""fill_holes.py <wrap.npz>: close holes in an AI head covering (12 Nov: the Tripo hijab has gaps on the crown that showed the scalp).
Boundary loops are found; the largest boundary (face opening joined to the hem) is kept open, every other loop is closed with a fan around its centre
(missing cloth added, nothing existing is moved). New corners take the loop's mean UV. Writes the npz in place."""
import sys, numpy as np
from collections import defaultdict
z = dict(np.load(sys.argv[1])); G, F, uv = z["G"], z["F"], z["uv"]
E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
u, c = np.unique(E, axis=0, return_counts=True); bnd = u[c == 1]
adj = defaultdict(list)
for a, b in bnd: adj[a].append(b); adj[b].append(a)
seen, loops = set(), []
for s in adj:
    if s in seen: continue
    loop, prev, cur = [s], None, s; seen.add(s)
    while True:
        nx = [n for n in adj[cur] if n != prev and (n not in seen or (n == s and len(loop) > 2))]
        if not nx: break
        n = nx[0]
        if n == s: break
        loop.append(n); seen.add(n); prev, cur = cur, n
    loops.append(loop)
L = sorted(loops, key=lambda l: -sum(np.linalg.norm(G[l[i]] - G[l[(i + 1) % len(l)]]) for i in range(len(l))))
print("boundary loops: %d, perimeters cm: %s" % (len(L), [round(100 * sum(np.linalg.norm(G[l[i]] - G[l[(i + 1) % len(l)]]) for i in range(len(l))), 1) for l in L[:8]]))
# per-vertex uv (mean of its corners) for the new triangles
vuv = np.zeros((len(G), 2)); cnt = np.zeros(len(G))
np.add.at(vuv, F.ravel(), uv.reshape(-1, 2)); np.add.at(cnt, F.ravel(), 1); vuv /= np.maximum(cnt, 1)[:, None]
newV, newF, newUV = [], [], []
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
_, lab = connected_components(sp.coo_matrix((np.ones(len(bnd)), (bnd[:, 0], bnd[:, 1])), shape=(len(G), len(G))), directed=False)
vs = np.unique(bnd); big = np.bincount(lab[vs]).argmax()          # the real opening (face + hem) is the largest boundary component
for l in L:
    if len(l) < 3 or lab[l[0]] == big: continue
    ci = len(G) + len(newV); newV.append(G[l].mean(0)); muv = vuv[l].mean(0)
    for i in range(len(l)):
        a, b = l[i], l[(i + 1) % len(l)]
        newF.append([a, b, ci]); newUV.append([vuv[a], vuv[b], muv])
if newV:
    G2 = np.vstack([G, newV]); F2 = np.vstack([F, newF]); uv2 = np.concatenate([uv, np.array(newUV)])
    # orient each new fan like its neighbours: flip if its normal points into the head (toward the wrap centre)
    cen = G.mean(0); n = np.cross(G2[F2[len(F):, 1]] - G2[F2[len(F):, 0]], G2[F2[len(F):, 2]] - G2[F2[len(F):, 0]])
    flip = ((G2[F2[len(F):]].mean(1) - cen) * n).sum(1) < 0; Fn = F2[len(F):]; Fn[flip] = Fn[flip][:, [0, 2, 1]]; Un = uv2[len(F):]; Un[flip] = Un[flip][:, [0, 2, 1]]
    z["G"], z["F"], z["uv"] = G2, F2, uv2
np.savez(sys.argv[1], **z); print("holes closed: %d (%d triangles added)" % (len(newV), len(newF)))
