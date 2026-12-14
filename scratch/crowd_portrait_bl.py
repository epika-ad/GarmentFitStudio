# Blender: front portrait of a crowd original (Unreal-exported FBX + its textures) at the camera in cam.json (Unreal mesh space, cm),
# texture colours only, 1024x1024, fov 30. argv after "--": crowd dir, name
import bpy, json, math, sys, os
from mathutils import Vector
D, N = sys.argv[sys.argv.index("--") + 1:][:2]; W = os.path.join(D, N)
cams = json.load(open(os.path.join(W, "cam.json"))); meas = json.load(open(os.path.join(W, "meas.json")))["bones"]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.fbx(filepath=os.path.join(D, N + ".fbx"))
arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
def bw(*names):
    for n in names:
        if n in arm.data.bones: return arm.matrix_world @ arm.data.bones[n].head_local
hb = bw("head", "Head"); sb = bw("spine_05", "spine_03", "Spine2")
ue_h, ue_s = Vector(meas["head"]), Vector(meas["spine_05"])
k = (ue_h.z - ue_s.z) / (hb.z - sb.z); sy = 1 if (ue_h.y - ue_s.y) * (hb.y - sb.y) > 0 else -1
def to_bl(p): return Vector((p[0] / k, sy * p[1] / k, p[2] / k))
for o in bpy.context.scene.objects:
    if o.type != "MESH": continue
    for i, slot in enumerate(o.material_slots):
        tp = os.path.join(D, "%s_slot%d.png" % (N, i))
        if not os.path.isfile(tp) or slot.material is None: continue
        m = slot.material; m.use_nodes = True; nt = m.node_tree; bs = nt.nodes.get("Principled BSDF")
        im = nt.nodes.new("ShaderNodeTexImage"); im.image = bpy.data.images.load(tp)
        if bs: nt.links.new(im.outputs["Color"], bs.inputs["Base Color"])
sc = bpy.context.scene; sc.render.engine = "BLENDER_WORKBENCH"; sc.display.shading.light = "FLAT"; sc.display.shading.color_type = "TEXTURE"
sc.render.resolution_x = 1024; sc.render.resolution_y = 1024; sc.view_settings.view_transform = "Standard"
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.sensor_fit = "HORIZONTAL"; cam.data.angle = math.radians(30.0); cam.data.clip_start = 0.01
c = cams["posY"]; loc = to_bl(c["loc"]); fy = 1 if c["rot"][1] < 0 else -1
tgt = to_bl([c["loc"][0], c["loc"][1] - fy * 85, c["loc"][2]])
cam.location = loc; cam.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
sc.render.filepath = os.path.join(W, "portrait_posY.png"); bpy.ops.render.render(write_still=True); print("PORTRAIT", N, "k %.3f sy %d" % (k, sy))
