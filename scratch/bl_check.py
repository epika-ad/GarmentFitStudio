import bpy, sys, numpy as np
a = sys.argv[sys.argv.index("--") + 1:]
res = {}
for tag, f in (("orig", a[0]), ("mine", a[1])):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=f)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE"); me = max((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: len(o.data.vertices))
    dg = bpy.context.evaluated_depsgraph_get(); ev = me.evaluated_get(dg)
    V = np.array([(me.matrix_world @ v.co)[:] for v in ev.data.vertices])
    heads = {b.name: (arm.matrix_world @ b.head_local)[:] for b in arm.data.bones}
    res[tag] = (V, heads, len(me.vertex_groups), me.modifiers[0].type if me.modifiers else None)
    print("BL", tag, "verts", len(V), "bones", len(arm.data.bones), "groups", len(me.vertex_groups), "mod", res[tag][3], "bbox", V.min(0).round(3), V.max(0).round(3))
Vo, Ho = res["orig"][:2]; Vm, Hm = res["mine"][:2]
print("BL vert diff", np.abs(Vo - Vm).max() if len(Vo) == len(Vm) else "count differs")
print("BL head diff", max(np.abs(np.array(Ho[k]) - np.array(Hm[k])).max() for k in Ho if k in Hm), "missing", [k for k in Ho if k not in Hm][:5])
