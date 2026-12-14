"""Unreal Engine side: an import script for a job's results, and three ways to run it.

1. Send to a running editor through Unreal's Python remote execution (Project Settings > Plugins > Python > Enable Remote Execution).
2. Copy `py "<script>"` and paste it in the editor's Output Log (Cmd).
3. Open the project with the script (-ExecCmds), when the editor isn't running.
"""
from __future__ import annotations

import glob
import json
import os
import socket
import struct
import subprocess
import time
import uuid

SCRIPT = r'''# GarmentFit Studio: import a job's results into Unreal. Run in the editor: Output Log > Cmd > py "<this file>"
import json, os, unreal
JOB = json.loads(r"""__JOB__""")
EAL = unreal.EditorAssetLibrary; AT = unreal.AssetToolsHelpers.get_asset_tools(); MEL = unreal.MaterialEditingLibrary
log = []
def say(m):
    log.append(m); unreal.log("[GarmentFit] " + m)

def find_skeleton():
    p = JOB.get("ue_skeleton_mesh")
    if p and EAL.does_asset_exist(p):
        a = unreal.load_asset(p)
        return (a.get_editor_property("skeleton") if isinstance(a, unreal.SkeletalMesh) else a), a
    bp = JOB.get("ue_blueprint")
    if bp and EAL.does_asset_exist(bp):
        Sb = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem); SL = unreal.SubobjectDataBlueprintFunctionLibrary
        for hd in Sb.k2_gather_subobject_data_for_blueprint(unreal.load_asset(bp)):
            ob = SL.get_object(SL.get_data(hd))
            if isinstance(ob, unreal.SkeletalMeshComponent) and str(SL.get_variable_name(SL.get_data(hd))) == "Body":
                m = ob.get_editor_property("skeletal_mesh_asset")
                if m:
                    return m.get_editor_property("skeleton"), m
    raise RuntimeError("No skeleton: set the character's Unreal body mesh (or Blueprint) in GarmentFit Studio > Characters.")

def import_mesh(fbx, dest, name, skel):
    t = unreal.AssetImportTask(); t.filename = fbx; t.destination_path = dest; t.destination_name = name; t.automated = True; t.replace_existing = True; t.save = False
    o = unreal.FbxImportUI(); o.import_mesh = True; o.import_as_skeletal = True; o.mesh_type_to_import = unreal.FBXImportType.FBXIT_SKELETAL_MESH
    o.import_animations = False; o.import_materials = False; o.import_textures = False; o.create_physics_asset = False; o.skeleton = skel
    t.options = o; AT.import_asset_tasks([t]); a = unreal.load_asset(dest + "/" + name)
    if a is None:
        raise RuntimeError("Import failed: " + fbx)
    return a

def import_texture(path, dest, name, kind):
    t = unreal.AssetImportTask(); t.filename = path; t.destination_path = dest; t.destination_name = name; t.automated = True; t.replace_existing = True; t.save = True
    AT.import_asset_tasks([t]); tex = unreal.load_asset(dest + "/" + name)
    if kind == "normal":
        tex.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_NORMALMAP); tex.set_editor_property("srgb", False)
    elif kind in ("roughness", "metallic"):
        tex.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_MASKS); tex.set_editor_property("srgb", False)
    EAL.save_loaded_asset(tex); return tex

def make_material(dest, name, tex):
    mp = dest + "/" + name
    mat = unreal.load_asset(mp) if EAL.does_asset_exist(mp) else AT.create_asset(name, dest, unreal.Material, unreal.MaterialFactoryNew())
    rows = (("diffuse", unreal.MaterialProperty.MP_BASE_COLOR, None, "RGB"), ("normal", unreal.MaterialProperty.MP_NORMAL, unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL, "RGB"),
            ("roughness", unreal.MaterialProperty.MP_ROUGHNESS, unreal.MaterialSamplerType.SAMPLERTYPE_MASKS, "R"), ("metallic", unreal.MaterialProperty.MP_METALLIC, unreal.MaterialSamplerType.SAMPLERTYPE_MASKS, "R"))
    for i, (kind, prop, sampler, ch) in enumerate(rows):
        if not tex.get(kind):
            continue
        tx = import_texture(tex[kind], dest, "T_%s_%s" % (name[2:], {"diffuse": "D", "normal": "N", "roughness": "R", "metallic": "M"}[kind]), kind)
        s = MEL.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -500, 300 * i); s.set_editor_property("texture", tx)
        if sampler:
            s.set_editor_property("sampler_type", sampler)
        MEL.connect_material_property(s, ch, prop)
        if kind == "diffuse" and tex.get("masked"):   # 12 Nov: alpha in the colour texture = see-through pixels (painted skin at a cut edge)
            MEL.connect_material_property(s, "A", unreal.MaterialProperty.MP_OPACITY_MASK)
            mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_MASKED); mat.set_editor_property("two_sided", True)
    mat.set_editor_property("used_with_skeletal_mesh", True); MEL.recompile_material(mat); EAL.save_loaded_asset(mat)
    return mat

def assign(mesh, pick):
    mm = mesh.materials
    for i in range(len(mm)):
        s = mm[i]; mi = pick(str(s.material_slot_name))
        if mi:
            s.material_interface = mi
        mm[i] = s
    mesh.set_editor_property("materials", mm)

skel, body_mesh = find_skeleton(); D = JOB["ue_folder"].rstrip("/")
say("skeleton %s, destination %s" % (skel.get_path_name(), D))
made = {}
for it in JOB["items"]:
    a = import_mesh(it["fbx"], D, it["asset"], skel)
    if it["role"] == "body":
        skins = {str(s.material_slot_name): s.material_interface for s in body_mesh.materials}
        assign(a, lambda n: skins.get(n) or (body_mesh.materials[0].material_interface if body_mesh.materials else None))
    elif it.get("textures"):
        mat = make_material(D, "M_" + it["asset"][3:] if it["asset"].startswith("SK_") else "M_" + it["asset"], it["textures"])
        assign(a, lambda n: mat)
    else:
        assign(a, lambda n: unreal.load_asset(D + "/" + n) if EAL.does_asset_exist(D + "/" + n) else None)
    EAL.save_loaded_asset(a, False); made[it["role"]] = a; say("imported %s -> %s" % (os.path.basename(it["fbx"]), a.get_path_name()))

if JOB.get("attach") and JOB.get("ue_blueprint"):
    Sb = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem); SL = unreal.SubobjectDataBlueprintFunctionLibrary
    bp = unreal.load_asset(JOB["ue_blueprint"]); H, C = {}, {}
    for hd in Sb.k2_gather_subobject_data_for_blueprint(bp):
        d = SL.get_data(hd); ob = SL.get_object(d)
        if ob:
            k = str(SL.get_variable_name(d)); H[k] = hd; C[k] = ob
    if "body" in made and "Body" in C:
        C["Body"].set_editor_property("skeletal_mesh_asset", made["body"]); say("Blueprint: Body = hidden body")
    for it in JOB["items"]:
        if it["role"] == "body":
            continue
        k = it["component"]
        if k not in C:
            nh, fail = Sb.add_new_subobject(unreal.AddNewSubobjectParams(parent_handle=H["Body"], new_class=unreal.SkeletalMeshComponent, blueprint_context=bp))
            Sb.rename_subobject(nh, unreal.Text(k)); C[k] = SL.get_object(SL.get_data(nh))
        C[k].set_editor_property("skeletal_mesh_asset", made[it["role"]]); say("Blueprint: %s = %s" % (k, made[it["role"]].get_name()))
    unreal.BlueprintEditorLibrary.compile_blueprint(bp); EAL.save_loaded_asset(bp, False)
    say("Blueprint compiled and saved. Respawn level copies of it if they look stale.")
open(JOB["log"], "w").write("\n".join(log) + "\nok\n")
'''

ROLE_COMPONENT = {"cloth": "Outfit", "hat": "Hat", "shoes": "Shoes"}


def job_items(res, name):
    """Meshes to import from a job result: (role, fbx, asset name, textures)."""
    out = []
    view = res.get("view") or []
    od = res.get("out_dir") or ""
    for v in view:
        role, f = v.get("role"), v.get("path")
        if role in ("face",) or not f or not os.path.isfile(f):
            continue
        if role == "body" and od and os.path.normcase(os.path.dirname(os.path.abspath(f))) != os.path.normcase(os.path.abspath(od)):
            continue                                     # the character's own body, not a hidden body made by the job
        tex = {}
        if v.get("texture"):
            base = v["texture"][:-6] if v["texture"].endswith("_D.png") else None
            if base:
                for k, s in (("diffuse", "_D"), ("normal", "_N"), ("roughness", "_R"), ("metallic", "_M")):
                    if os.path.isfile(base + s + ".png"):
                        tex[k] = (base + s + ".png").replace("\\", "/")
        if tex.get("diffuse"):
            try:
                import cv2 as _cv
                _im = _cv.imread(tex["diffuse"], _cv.IMREAD_UNCHANGED)
                if _im is not None and _im.ndim == 3 and _im.shape[2] == 4 and (_im[:, :, 3] < 128).any():
                    tex["masked"] = True
            except Exception:
                pass
        suffix = {"body": "BodyHidden", "cloth": "Outfit", "hat": "Hat", "shoes": "Shoes"}.get(role, role.title())
        out.append(dict(role=role, fbx=os.path.abspath(f).replace("\\", "/"), asset="SK_%s_%s" % (name, suffix), textures=tex,
                        component=ROLE_COMPONENT.get(role, suffix)))
    return out


def write_import_script(res, character: dict, name, attach=False):
    od = res.get("out_dir") or os.getcwd()
    job = dict(items=job_items(res, name), ue_skeleton_mesh=character.get("ue_skeleton_mesh", ""), ue_blueprint=character.get("ue_blueprint", ""),
               ue_folder=character.get("ue_folder") or "/Game/GarmentFit/%s" % name, attach=bool(attach),
               log=os.path.join(od, "ue_import.log").replace("\\", "/"))
    if not job["items"]:
        raise ValueError("This job has no meshes to import.")
    path = os.path.join(od, "ue_import.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(SCRIPT.replace("__JOB__", json.dumps(job, indent=1)))
    return path, job


def console_command(script):
    return 'py "%s"' % script.replace("\\", "/")


# -------------------------------------------------------------------------------------------- Python remote execution
MCAST = ("239.0.0.1", 6766)


def _msg(kind, source, dest=None, data=None):
    m = {"version": 1, "magic": "ue_py", "type": kind, "source": source}
    if dest:
        m["dest"] = dest
    if data is not None:
        m["data"] = data
    return json.dumps(m).encode("utf-8")


def find_editors(timeout=1.5):
    """Running Unreal editors with remote execution on: list of pong data dicts (project_name, engine_version, node_id ...)."""
    me = str(uuid.uuid4())
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 0)
        s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
        s.bind(("0.0.0.0", MCAST[1]))
        s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, socket.inet_aton(MCAST[0]) + socket.inet_aton("0.0.0.0"))
        s.settimeout(0.25)
        s.sendto(_msg("ping", me), MCAST)
        found, t0 = {}, time.time()
        while time.time() - t0 < timeout:
            try:
                data, _ = s.recvfrom(65536)
            except socket.timeout:
                continue
            try:
                m = json.loads(data.decode("utf-8"))
            except ValueError:
                continue
            if m.get("magic") == "ue_py" and m.get("type") == "pong":
                found[m["source"]] = dict(m.get("data") or {}, node_id=m["source"])
        return list(found.values()), (s, me)
    except OSError:
        s.close()
        return [], None


def run_in_editor(script_path, node=None, timeout=600):
    """Run a script file in a running editor. Returns (ok, text)."""
    nodes, chan = find_editors()
    if not nodes:
        if chan:
            chan[0].close()
        return False, ("No running Unreal editor answered. In the editor: Edit > Project Settings > Plugins > Python > "
                       "Enable Remote Execution, or paste the command in the Output Log instead.")
    s, me = chan
    node = node or nodes[0]["node_id"]
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        srv.bind(("127.0.0.1", 0)); srv.listen(1); srv.settimeout(10)
        port = srv.getsockname()[1]
        s.sendto(_msg("open_connection", me, node, {"command_ip": "127.0.0.1", "command_port": port}), MCAST)
        conn, _ = srv.accept(); conn.settimeout(timeout)
        conn.sendall(_msg("command", me, node, {"command": script_path.replace("\\", "/"), "unattended": True, "exec_mode": "ExecuteFile"}))
        buf = b""
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                break
            buf += chunk
            try:
                m = json.loads(buf.decode("utf-8")); break
            except ValueError:
                continue
        conn.close()
        s.sendto(_msg("close_connection", me, node), MCAST)
        d = (m or {}).get("data", {})
        text = "\n".join(o.get("output", "") for o in d.get("output", []))
        return bool(d.get("success")), (text or str(d.get("result", "")))
    except (OSError, ValueError, UnboundLocalError) as e:
        return False, "Remote execution failed: %s" % e
    finally:
        srv.close(); s.close()


# ------------------------------------------------------------------------------------------------- open the editor
def find_project(start):
    d = os.path.abspath(start)
    for _ in range(8):
        f = glob.glob(os.path.join(d, "*.uproject"))
        if f:
            return f[0]
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    return ""


def find_editor_exe(project=""):
    cands = []
    try:
        assoc = json.load(open(project, encoding="utf-8")).get("EngineAssociation", "") if project else ""
    except (OSError, ValueError):
        assoc = ""
    try:
        import winreg
        for root, key in ((winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\EpicGames\Unreal Engine\%s" % assoc), (winreg.HKEY_CURRENT_USER, r"Software\Epic Games\Unreal Engine\Builds")):
            try:
                with winreg.OpenKey(root, key) as k:
                    if root == winreg.HKEY_LOCAL_MACHINE:
                        cands.append(winreg.QueryValueEx(k, "InstalledDirectory")[0])
                    else:
                        i = 0
                        while True:
                            n, v, _ = winreg.EnumValue(k, i); i += 1
                            if n == assoc or assoc in n:
                                cands.append(v)
            except OSError:
                pass
    except ImportError:
        pass
    cands += glob.glob(r"D:\JW\UE_5*") + glob.glob(r"C:\Program Files\Epic Games\UE_5*")
    for c in cands:
        exe = os.path.join(c, "Engine", "Binaries", "Win64", "UnrealEditor.exe")
        if os.path.isfile(exe):
            return exe
    return ""


def editor_running():
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq UnrealEditor.exe", "/NH"], capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return "UnrealEditor.exe" in out
    except (OSError, subprocess.SubprocessError):
        return False


def open_editor_with(script, project, editor):
    if not (project and os.path.isfile(project) and editor and os.path.isfile(editor)):
        raise ValueError("Set the Unreal project and editor in Settings.")
    subprocess.Popen([editor, project, '-ExecCmds=py "%s"' % script.replace("\\", "/")], close_fds=True)
