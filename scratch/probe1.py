import ufbx, numpy as np
s = ufbx.load_file("../GarmentFit/work/target_body.fbx")
st = s.settings
print("axes", st.axes.right, st.axes.up, st.axes.front, "unit_m", st.unit_meters, flush=True)
print("meshes", [(m.name, m.num_vertices, m.num_indices, m.num_faces, len(m.skin_deformers)) for m in s.meshes], flush=True)
print("nodes", len(s.nodes), "bones", len(s.bones), flush=True)
m = s.meshes[0]; sk = m.skin_deformers[0]
print("clusters", len(sk.clusters), [c.name for c in sk.clusters[:3]], flush=True)
c = sk.clusters[0]
print("CLUSTER", [a for a in dir(c) if not a.startswith('_')], flush=True)
print("NODE", [a for a in dir(s.nodes[1]) if not a.startswith('_')], flush=True)
print("MESH", [a for a in dir(m) if not a.startswith('_')], flush=True)
