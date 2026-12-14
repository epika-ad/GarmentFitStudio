import ufbx, sys
s = ufbx.load_file("../GarmentFit/work/target_body.fbx")
m = s.meshes[0]
print("A", flush=True); sd = m.skin_deformers; print("B", type(sd), flush=True)
sk = sd[0]; print("C", flush=True)
cl = sk.clusters; print("D", len(cl), flush=True)
c = cl[0]; print("E", flush=True)
print(c.bone_node.name if c.bone_node else None, flush=True)
print(len(c.vertices), len(c.weights), flush=True)
print(c.geometry_to_bone, flush=True)
print(c.bind_to_world, flush=True)
