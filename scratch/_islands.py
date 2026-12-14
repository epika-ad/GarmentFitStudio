import sys, numpy as np; sys.path.insert(0, ".")
if __name__ == "__main__":
    import trimesh
    run = sys.argv[1]; z = np.load(run + "/debug_fit.npz"); G = z["GR"]; F = z["F"][z["keep"]]
    m = trimesh.Trimesh(G, F, process=False); cc = trimesh.graph.connected_components(m.face_adjacency, min_len=1)
    sizes = sorted([(len(c), G[np.unique(F[c])].mean(0), np.ptp(G[np.unique(F[c])], 0)) for c in cc], key=lambda x: -x[0])
    print("components", len(sizes))
    for n, c, e in sizes[:12]: print("  %6d tris  centre %s  size cm %s" % (n, c.round(2), (100 * e).round(1)))
