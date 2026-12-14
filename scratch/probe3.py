import ufbx, time, numpy as np
t=time.time(); s = ufbx.load_file("../GarmentFit/work/target_body.fbx"); print("load %.2fs"%(time.time()-t), flush=True)
m = s.meshes[0]
for a in ("vertices","vertex_indices","faces","vertex_uv","vertex_normal","face_material","materials","vertex_position"):
    try:
        v = getattr(m, a); print(a, type(v).__name__, len(v) if hasattr(v,'__len__') else '', flush=True)
    except Exception as e: print(a, "ERR", e, flush=True)
t=time.time()
try:
    arr = np.asarray(m.vertices); print("asarray vertices", arr.shape, arr.dtype, "%.3fs"%(time.time()-t), flush=True)
except Exception as e: print("asarray fail", e, flush=True)
t=time.time(); V = np.array([(p.x,p.y,p.z) for p in m.vertices]); print("list vertices", V.shape, "%.3fs"%(time.time()-t), flush=True)
vp = m.vertex_position; print("vp", type(vp).__name__, [x for x in ("values","indices","exists","unique_per_vertex") if hasattr(type(vp), x)], flush=True)
print(type(vp.values).__name__, len(vp.values), len(vp.indices), flush=True)
t=time.time(); I = np.asarray(vp.indices); print("idx asarray", I.shape, I.dtype, "%.3f"%(time.time()-t), flush=True)
uv = m.vertex_uv; print("uv", uv.exists, len(uv.values), len(uv.indices), flush=True)
f = m.faces[0]; print("face", f.index_begin, f.num_indices, flush=True)
n = s.nodes[5]; print("node", n.name, n.parent.name, n.is_bone if hasattr(type(n),'is_bone') else '', n.local_transform, flush=True)
print(n.node_to_world, flush=True)
print("bind", s.meshes[0].skin_deformers[0].clusters[10].bone_node.name, s.meshes[0].skin_deformers[0].clusters[10].bind_to_world, len(s.meshes[0].skin_deformers[0].clusters[10].vertices), flush=True)
print("mesh node", m.instances[0].name if hasattr(type(m),'instances') else '', m.instances[0].geometry_to_world, flush=True)
