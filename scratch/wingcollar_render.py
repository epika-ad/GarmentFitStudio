# wingcollar_render.py (Blender -b -P ... -- <dir> [tag]): preview of the wing collar on the head + body + outfit (scene.npz / collar.npz).
# Options via env WC_R='{"pose": "neutral"|"turn_left"|"turn_right"|"nod"|"lookup", "outfit": "orig"|"trim"|"none",
#                       "views": ["front", "q", "side", "backq", "back", "high", "qr"], "res": 800, "dist": 0.55, "lens": 85,
#                       "mark": true (old collar faces in red), "plain": false (no textures)}'
# Writes <dir>/pv_<tag>_<view>.png
import bpy, sys, numpy as np, os, math, json
from mathutils import Vector
args = sys.argv[sys.argv.index("--") + 1:]; D = os.path.abspath(args[0]); TAG = args[1] if len(args) > 1 else "a"
O = dict(pose="neutral", outfit="orig", views=["front", "q", "side", "backq"], res=800, dist=0.55, lens=85, mark=False, plain=False,
         target_up=0.045, elev=4.0)
O.update(json.loads(os.environ.get("WC_R", "{}")))
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
S = np.load(D + "/scene.npz", allow_pickle=True); C = np.load(D + "/collar.npz")


def mat_simple(name, col, rough=0.6, spec=0.4, sss=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = col; b.inputs["Roughness"].default_value = rough
    for k, v in (("Specular IOR Level", spec), ("Subsurface Weight", sss)):
        try: b.inputs[k].default_value = v
        except Exception: pass
    return m


def mesh(name, V, T, mats, uv=None, fmat=None, smooth=True):
    me = bpy.data.meshes.new(name); me.from_pydata(np.asarray(V).tolist(), [], np.asarray(T).tolist()); me.update()
    if smooth:
        for p in me.polygons: p.use_smooth = True
    if uv is not None:
        ul = me.uv_layers.new(name="UVMap"); ul.data.foreach_set("uv", np.asarray(uv, np.float32).reshape(-1))
    o = bpy.data.objects.new(name, me); sc.collection.objects.link(o)
    for m in mats: o.data.materials.append(m)
    if fmat is not None:
        me.polygons.foreach_set("material_index", np.asarray(fmat, np.int32)); me.update()
    return o


skin = mat_simple("skin", (0.60, 0.42, 0.33, 1), 0.55, 0.35, 0.05)
pose = O["pose"]
FV = S["FV_" + pose] if ("FV_" + pose) in S.files else S["FV"]
if not O.get("noskin"):
    mesh("Face", FV, S["FT"], [skin])
    if not O.get("nobody"): mesh("Body", S["BV"], S["BT"], [skin])
if O["outfit"] != "none":
    GT = S["GT"]; GUV = S["GUV"]
    keep = np.ones(len(GT), bool)
    if O["outfit"] == "trim" and "GDEL" in S.files:
        keep[S["GDEL"]] = False
    if O["plain"] or "TEX" not in S.files:
        gm = mat_simple("cloth", (0.30, 0.30, 0.32, 1), 0.85, 0.2)
    else:
        gm = bpy.data.materials.new("cloth"); gm.use_nodes = True; nt = gm.node_tree; b = nt.nodes["Principled BSDF"]
        im = nt.nodes.new("ShaderNodeTexImage"); im.image = bpy.data.images.load(str(S["TEX"]))
        nt.links.new(im.outputs["Color"], b.inputs["Base Color"]); b.inputs["Roughness"].default_value = 0.8
        try: b.inputs["Specular IOR Level"].default_value = 0.25
        except Exception: pass
    mats = [gm]; fm = None
    if O["mark"] and "GDEL" in S.files:
        mats.append(mat_simple("mark", (0.9, 0.05, 0.05, 1), 0.6)); fm = np.zeros(len(GT), np.int32); fm[S["GDEL"]] = 1; fm = fm[keep]
    mesh("Outfit", S["GV"], GT[keep], mats, uv=GUV[keep], fmat=fm)
if len(C["F"]) and not O.get("nocollar"):
    linen = mat_simple("linen", (0.86, 0.86, 0.83, 1), 0.42, 0.45, 0.02)
    mesh("Collar", C["V"], C["F"], [linen])

eng = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in eng else "BLENDER_EEVEE"
sc.render.resolution_x = O["res"]; sc.render.resolution_y = O["res"]
try: sc.view_settings.view_transform = "AgX"
except Exception: pass
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.42, 0.45, 0.50, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 1.0
for rot, e in (((50, 0, 25), 4.2), ((65, 0, -110), 1.4), ((100, 0, 170), 1.8)):     # key from front-left-top, fill, rim from behind
    l = bpy.data.lights.new("l", "SUN"); l.energy = e; l.angle = math.radians(8)
    lo = bpy.data.objects.new("l", l); lo.rotation_euler = [math.radians(a) for a in rot]; sc.collection.objects.link(lo)
n1 = Vector(S["n1"].tolist()); ax = Vector(S["ax"].tolist()); tgt = n1 + ax * O["target_up"]
cam = bpy.data.cameras.new("c"); cam.lens = O["lens"]; co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co
cam.clip_start = 0.01
VIEWS = {"front": (0, None), "q": (-40, None), "side": (-90, None), "backq": (-145, None), "back": (180, None), "qr": (40, None),
         "sider": (90, None), "high": (-20, 38), "highf": (0, 35)}
for k in O["views"]:
    a, el = VIEWS[k]; el = O["elev"] if el is None else el
    r = O["dist"]; aa = math.radians(a - 90); e = math.radians(el)
    co.location = tgt + Vector((r * math.cos(aa) * math.cos(e), r * math.sin(aa) * math.cos(e), r * math.sin(e)))
    d = tgt - co.location; co.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = D + "/pv_%s_%s.png" % (TAG, k); bpy.ops.render.render(write_still=True)
print("rendered", TAG)
