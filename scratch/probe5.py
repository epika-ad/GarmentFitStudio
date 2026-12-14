import ufbx, numpy as np, sys
f = sys.argv[1]; s = ufbx.load_file(f)
nodes = s.nodes; print("nodes", len(nodes), flush=True)
for i in range(len(nodes)):
    n = nodes[i]
    mesh = n.mesh
    if mesh is not None:
        g = n.geometry_to_world
        print("node", i, n.name, "mesh", mesh.name, "g2w diag", round(g.c0.x,4), round(g.c1.y,4), round(g.c2.z,4), "t", round(g.c3.x,3), round(g.c3.y,3), round(g.c3.z,3), flush=True)
        print("   c1", g.c1, "c2", g.c2, flush=True)
