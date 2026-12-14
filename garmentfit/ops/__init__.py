"""The operations of GarmentFit Studio, declared once for the app, the command line and the job runner.

  fit       AI garment (Meshy, Tripo ...) -> skinned to the character, quality gates, hidden body
  transfer  Character Creator outfit -> the character, keeping its exact tailoring
  hat       hat -> head (uniform scale, seated on the hat line)
  shoes     rigid, foot-fitted shoes for a fit result
  mask      hidden body for any set of outfit pieces
"""
from __future__ import annotations

import os
import time

import numpy as np

from garmentfit.ops.base import Ctx, Op, Param, output, out_name, result

GARMENT_FILT = "3D files (*.fbx *.glb *.gltf *.obj)"
FBX_FILT = "FBX (*.fbx)"
MESH_FILT = "Meshes (*.fbx *.obj *.glb *.gltf)"


def _out_dir(p, name):
    d = os.path.join(p["out"], name)
    os.makedirs(d, exist_ok=True)
    return d


def _load_face(path):
    if not path:
        return None
    from garmentfit.io import worker
    try:
        return worker.call("load_body", path)
    except Exception:  # noqa: BLE001  (a face without skin weights still renders)
        return worker.call("load_garment", path)


def _visible(b, hid):
    from garmentfit.core import bodymask
    return bodymask.visible_mask_vertices(b, hid) if hid is not None else None


# ------------------------------------------------------------------------------------------------------------------- fit

def run_fit(p, ctx: Ctx):
    from dataclasses import asdict
    from garmentfit import license as lic
    from garmentfit.pipeline import Options, run
    licensed, _, left = lic.status()
    name = out_name(p, p["garment"]); out = _out_dir(p, name)
    opt = Options(garment_type=p["type"], cover=p["cover"] or "auto", triangles=int(p["triangles"]), margin_mm=float(p["margin_mm"]), slim=float(p["slim"]),
                  sleeve_fit=bool(p["sleeve_fit"]), keep_garment_shoes=bool(p["keep_shoes"]), hide_body=bool(p["hide_body"]), collar=p["collar"],
                  neck_follow=float(p["neck_follow"]), texture_max=int(p["texture_max"]), flip_normal_green=bool(p["flip_green"]),
                  speck_clean=bool(p["speck_clean"]), auto_retry=bool(p["auto_retry"]), watermark=not licensed, export=licensed or (left or 0) > 0)
    r = run(p["garment"], p["body"], out, opt, face_path=p.get("face") or None, name=name, log=ctx.log, progress=lambda f, m: ctx.progress(f, m))
    if r.error:
        return result(False, error=r.error, out_dir=out)
    if r.fbx and not licensed:
        lic.count_export()
    outs = [output(r.fbx, "Garment (skinned)")] if r.fbx else []
    for k, v in r.textures.items():
        if isinstance(v, str) and os.path.isfile(v):
            outs.append(output(v, {"body_hidden": "Body, covered skin removed", "body_mask": "MetaHuman body mask"}.get(k, "Texture: %s" % k)))
    if r.report_html:
        outs.append(output(r.report_html, "Report"))
    view = [dict(path=r.textures.get("body_hidden") or p["body"], role="body")]
    if p.get("face"):
        view.append(dict(path=p["face"], role="face"))
    if r.fbx:
        view.append(dict(path=r.fbx, role="cloth", texture=r.textures.get("diffuse")))
    return result(r.ok, "%d of %d quality gates pass" % (r.passed, r.total), outs, r.gates, r.renders,
                  dict(detected=r.detected, options_used=r.options_used), view, out_dir=out)


# -------------------------------------------------------------------------------------------------------------- transfer

def run_transfer(p, ctx: Ctx):
    from garmentfit.ops import checks
    from garmentfit.ops.mask import hidden_body, write_hidden
    from garmentfit.ops.transfer import transfer
    name = out_name(p, p["cc"]); out = _out_dir(p, name)
    fbx = os.path.join(out, name + "_outfit.fbx")
    skin = p.get("skin_mats") or []; cloth = p.get("cloth_mats") or []
    if not skin or not cloth:
        from garmentfit.ops.transfer import guess_materials
        from garmentfit.io import worker
        names = worker.call("load_body", p["cc"]).material_names
        gs, gc = guess_materials(names); skin = skin or gs; cloth = cloth or gc
        ctx.log("materials: skin %s, cloth %s" % (skin, cloth))
    T = transfer(p["cc"], p["body"], fbx, skin, cloth, extra_mm=p["extra_mm"], bone_only=p["bone_only"], torso_rigid=p["torso_rigid"],
                 neck_rigid=p["neck_rigid"], no_collide=p["no_collide"], collide_face=p.get("face") if p["collide_face"] else None,
                 poke_push=p["poke_push"], arm_tubes=p["arm_tubes"], seam_weld_cm=p["seam_weld_cm"],
                 cc_joint_fix=(p.get("joint_list") or "all") if p["joint_fix"] else None, layers=p.get("layers") or None,
                 log=ctx.log, progress=lambda f, m: ctx.progress(0.75 * f, m))
    body = T["body"]; outs = [output(fbx, "Outfit (skinned)")]; hid = None
    if p["make_mask"]:
        ctx.progress(0.76, "Hidden body")
        b, hid, _, info = hidden_body(p["body"], [fbx], ray_cm=p["mask_ray_cm"], below_cm=p["mask_below_cm"], grow_cm=p["mask_grow_cm"], log=ctx.log, b=body)
        hb, mpng = write_hidden(b, hid, os.path.join(out, name + "_body_hidden.fbx"), os.path.join(out, name + "_body_mask.png"), log=ctx.log)
        outs += [output(hb, "Body, covered skin removed")] + ([output(mpng, "MetaHuman body mask")] if mpng else [])
    ctx.progress(0.86, "Pose tests")
    gates = checks.pose_gates(body, T["V"], T["WI"], T["WV"], visible=_visible(body, hid), log=ctx.log) + [checks.weight_gate(T["WV"])]
    renders = {}
    if p["renders"]:
        ctx.progress(0.92, "Check pictures")
        bf = body.faces[~hid] if hid is not None else body.faces
        renders = checks.render_outfit(out, body, bf, [dict(V=T["V"], F=T["F"], mat=T["mat"], WI=T["WI"], WV=T["WV"])], face=_load_face(p.get("face")),
                                       label=name)
    view = [dict(path=os.path.join(out, name + "_body_hidden.fbx") if hid is not None else p["body"], role="body")]
    if p.get("face"):
        view.append(dict(path=p["face"], role="face"))
    view.append(dict(path=fbx, role="cloth"))
    ok = all(g["ok"] for g in gates)
    r = result(ok, "%d of %d checks pass" % (sum(g["ok"] for g in gates), len(gates)), outs, gates, renders, T["stats"], view, out_dir=out)
    r["focus"] = "rest"
    return r


# ------------------------------------------------------------------------------------------------------------------ mask

def run_mask(p, ctx: Ctx):
    from garmentfit.ops import checks
    from garmentfit.ops.mask import hidden_body, write_hidden
    name = out_name(p, p["body"], "") if p.get("name") else out_name(p, p["outfits"][0]) + "_mask"
    out = _out_dir(p, name)
    b, hid, pieces, info = hidden_body(p["body"], p["outfits"], ray_cm=p["ray_cm"], below_cm=p["below_cm"], grow_cm=p["grow_cm"],
                                       poke_depth_cm=p["poke_depth_cm"], feet_in_shoes=p["feet_in_shoes"], log=ctx.log,
                                       progress=lambda f, m: ctx.progress(0.8 * f, m))
    hb, mpng = write_hidden(b, hid, os.path.join(out, name + "_body_hidden.fbx"), os.path.join(out, name + "_body_mask.png"), log=ctx.log)
    outs = [output(hb, "Body, covered skin removed")] + ([output(mpng, "MetaHuman body mask")] if mpng else [])
    ctx.progress(0.85, "Pose tests")
    V = np.vstack([x[0] for x in pieces]); WI = np.vstack([x[2] for x in pieces]); WV = np.vstack([x[3] for x in pieces])
    gates = checks.pose_gates(b, V, WI, WV, visible=_visible(b, hid), log=ctx.log)
    gates.append(dict(id="M1", name="Body triangles hidden", value=info["hidden_percent"], unit="%", limit="info", ok=True))
    renders = {}
    if p["renders"]:
        ctx.progress(0.92, "Check pictures")
        renders = checks.render_outfit(out, b, b.faces[~hid], [dict(V=x[0], F=x[1], mat=x[4].mat, WI=x[2], WV=x[3]) for x in pieces], label=name)
    view = [dict(path=hb, role="body")] + [dict(path=f, role="cloth") for f in p["outfits"]]
    return result(all(g["ok"] for g in gates), "%.1f %% of the body hidden" % info["hidden_percent"], outs, gates, renders, info, view, out_dir=out)


# ------------------------------------------------------------------------------------------------------------------- hat

def run_hat(p, ctx: Ctx):
    from garmentfit.ops import checks
    from garmentfit.ops.hat import fit_hat
    name = out_name(p, p["hat"]); out = _out_dir(p, name)
    fbx = os.path.join(out, name + "_hat.fbx")
    front = [float(x) for x in str(p["hat_front"]).split(",")]
    H = fit_hat(p["hat"], p["face"], p["body"], fbx, hat_mats=p.get("hat_mats") or None, source_head=p.get("source_head") or None,
                source_head_mats=p.get("source_head_mats") or None, hair=p.get("hair") or None, margin_mm=p["margin_mm"],
                hair_margin_mm=p["hair_margin_mm"], mode=p["mode"], hat_front=front, log=ctx.log, progress=lambda f, m: ctx.progress(0.85 * f, m))
    rep = H["report"]
    gates = [dict(id="H1", name="Scalp/hair points through the hat (of %d sampled)" % rep["scalp_points"], value=rep["pokes_percent"], unit="%", limit="< 1 %",
                  ok=rep["pokes_percent"] < 1.0),
             dict(id="H2", name="Rim gap to the head (median)", value=rep["rim_gap_mm_median"], unit="mm", limit="< 15", ok=rep["rim_gap_mm_median"] < 15),
             dict(id="H3", name="Uniform scale", value=rep["scale_uniform"], unit="x", limit="info", ok=True),
             dict(id="H4", name="Lift above the hat line", value=rep["lift_mm"], unit="mm", limit="info", ok=True)]
    renders = {}
    if p["renders"]:
        ctx.progress(0.9, "Check pictures")
        img = checks.load_texture(checks.matching_texture(p["hat"], H.get("textures")))
        renders = checks.render_outfit(out, H["body"], H["body"].faces, [dict(V=H["V"], F=H["F"], uv=H["uv"], mat=H["mat"], image=img, WI=H["WI"], WV=H["WV"])],
                                       face=H["face"], poses=(), zooms=("head",), label=name)
    outs = [output(fbx, "Hat (skinned to head)"), output(fbx + ".json", "Hat report")]
    view = [dict(path=p["body"], role="body"), dict(path=p["face"], role="face"), dict(path=fbx, role="hat", texture=checks.matching_texture(p["hat"], H.get("textures")))]
    r = result(H["ok"], "scale %.3f, lift %.1f mm, rim gap %.1f mm" % (rep["scale_uniform"], rep["lift_mm"], rep["rim_gap_mm_median"]),
               outs, gates, renders, rep, view, out_dir=out)
    r["focus"] = "head"
    return r


# ----------------------------------------------------------------------------------------------------------------- shoes

def _run_diffuse(run_dir):
    import glob
    f = sorted(glob.glob(os.path.join(run_dir, "textures", "*_D.png")))
    return f[0] if f else None


def run_shoes(p, ctx: Ctx):
    from garmentfit.ops import checks
    from garmentfit.ops.mask import hidden_body, write_hidden
    from garmentfit.ops.shoes import reshoe
    run_dir = p["run"]
    name = out_name(p, run_dir.rstrip("/\\")); out = _out_dir(p, name)
    oc, os_ = os.path.join(out, name + "_noshoes.fbx"), os.path.join(out, name + "_shoes.fbx")
    S = reshoe(run_dir, p["body"], oc, os_, collar_cm=p["collar_cm"], room_len_cm=p["room_len_cm"], room_w_cm=p["room_w_cm"], log=ctx.log,
               progress=lambda f, m: ctx.progress(0.6 * f, m))
    body = S["body"]; outs = [output(oc, "Garment without shoes"), output(os_, "Shoes (rigid, foot weights)")]; hid = None
    if p["make_mask"]:
        ctx.progress(0.62, "Hidden body")
        b, hid, _, info = hidden_body(p["body"], [oc, os_], ray_cm=p["mask_ray_cm"], below_cm=p["mask_below_cm"], grow_cm=p["mask_grow_cm"], log=ctx.log, b=body)
        hb, mpng = write_hidden(b, hid, os.path.join(out, name + "_body_hidden.fbx"), os.path.join(out, name + "_body_mask.png"), log=ctx.log)
        outs += [output(hb, "Body, covered skin removed")] + ([output(mpng, "MetaHuman body mask")] if mpng else [])
    ctx.progress(0.85, "Pose tests")
    c, s = S["cloth"], S["shoes"]
    gates = checks.pose_gates(body, np.vstack([c["V"], s["V"]]), np.vstack([c["WI"], s["WI"]]), np.vstack([c["WV"], s["WV"]]).astype(np.float32),
                              visible=_visible(body, hid), log=ctx.log)
    renders = {}
    if p["renders"]:
        ctx.progress(0.9, "Check pictures")
        tex = checks.load_texture(_run_diffuse(run_dir))
        pcs = [dict(c, image=tex), dict(s, image=tex)]
        renders = checks.render_outfit(out, body, body.faces[~hid] if hid is not None else body.faces, pcs, zooms=("feet",), label=name)
    dif = _run_diffuse(run_dir) or ""
    view = [dict(path=os.path.join(out, name + "_body_hidden.fbx") if hid is not None else p["body"], role="body"),
            dict(path=oc, role="cloth", texture=dif if os.path.isfile(dif) else None), dict(path=os_, role="shoes", texture=dif if os.path.isfile(dif) else None)]
    r = result(all(g["ok"] for g in gates), "shoes scale %s / %s" % (S["info"].get("scale_l"), S["info"].get("scale_r")), outs, gates, renders, S["info"], view, out_dir=out)
    r["focus"] = "feet"
    return r


# ------------------------------------------------------------------------------------------------------------- the list

COMMON_TAIL = [Param("out", "dir", "Output folder", "", "Each job writes a sub-folder named after it.", required=True),
               Param("name", "text", "Job name", "", "Optional. Defaults to the input file's name.")]

OPS = {
    "fit": Op("fit", "Fit AI garment", "Meshy / Tripo garment onto a character, with quality gates", "shirt", [
        Param("garment", "file", "Garment", "", "FBX, GLB or OBJ from your AI tool; keep its textures next to it.", GARMENT_FILT, required=True),
        Param("body", "file", "Body", "", "The character's body FBX with skeleton (from Unreal: Export > FBX).", FBX_FILT, role="body", required=True),
        Param("face", "file", "Face", "", "Optional, recommended for collars: the MetaHuman face FBX (its neck skin is in the face mesh).", FBX_FILT, role="face"),
        Param("type", "choice", "Garment type", "auto", "Auto detects suit / top / dress / trousers / full character from the shape.",
              choices=("auto", "suit", "top", "dress", "trousers", "coat", "full_character")),
        Param("cover", "choice", "Coverage", "auto", "Part of the body the garment covers, top:bottom.",
              choices=("auto", "jaw:floor", "jaw:ankle", "neck:floor", "neck:ankle", "jaw:thigh", "neck:hip", "waist:floor", "waist:ankle", "jaw:knee")),
        Param("margin_mm", "float", "Margin", 9.0, "Minimum gap between cloth and skin. Robes: 4.", lo=2, hi=30, step=0.5, suffix=" mm"),
        Param("slim", "float", "Slimness", 0.0, "Width around the body; 0.92 = 8 % slimmer. 0 = auto.", lo=0, hi=1.2, step=0.02),
        Param("keep_shoes", "bool", "Keep the garment's shoes", True),
        Param("hide_body", "bool", "Hide the body under the clothes", True, "Writes a trimmed body FBX and a MetaHuman body mask."),
        Param("collar", "choice", "Collar", "auto", "auto lowers collars over 8 cm and pushes them clear of the neck; keep leaves them.", choices=("auto", "keep", "push", "lower")),
        Param("sleeve_fit", "bool", "Turn sleeves onto the arms", True, advanced=True),
        Param("triangles", "int", "Triangle budget", 80000, "AI meshes have 300k-2.5M; 80k keeps detail and runs fast.", lo=20000, hi=300000, step=10000, advanced=True),
        Param("neck_follow", "float", "Collar follows neck", 0.85, lo=0, hi=1, step=0.05, advanced=True),
        Param("texture_max", "choice", "Texture size", "4096", choices=("4096", "2048", "8192"), advanced=True),
        Param("flip_green", "bool", "Normal map: flip green (Meshy -> Unreal)", True, advanced=True),
        Param("speck_clean", "bool", "Clean bright specks on dark cloth", True, "Turn off for woven cloth (tweed).", advanced=True),
        Param("auto_retry", "bool", "Try other settings if a gate fails", True, advanced=True),
    ] + COMMON_TAIL, run_fit,
        presets={"Default": {},
                 "Cassock / long robe (Dom recipe)": dict(type="dress", margin_mm=4.0, collar="keep", keep_shoes=True),
                 "Tailored suit": dict(type="suit", slim=0.92),
                 "Folk costume (wide trousers)": dict(type="suit", margin_mm=9.0, speck_clean=False)}),
    "transfer": Op("transfer", "Character Creator outfit", "CC clothes onto a MetaHuman, keeping the tailoring exactly", "suit", [
        Param("cc", "file", "CC character", "", "The Character Creator export (body + clothes, CC_Base skeleton).", FBX_FILT, role="cc", required=True),
        Param("body", "file", "Body", "", "The MetaHuman body FBX. Best: proportions set from the CC joints first.", FBX_FILT, role="body", required=True),
        Param("face", "file", "Face", "", "MetaHuman face FBX: collars collide with its neck.", FBX_FILT, role="face"),
        Param("skin_mats", "materials", "Skin materials", [], "CC skin slots (Std_Skin_*, Std_Nails). Empty = automatic.", source="cc"),
        Param("cloth_mats", "materials", "Cloth materials", [], "Slots that make the outfit. Empty = everything that is not skin, eyes, teeth or hair.", source="cc"),
        Param("bone_only", "bool", "Keep the outfit's exact shape (bone-only)", True, "The cloth only follows the bones. Right for tailored clothes.", group="Method"),
        Param("torso_rigid", "bool", "Torso as one piece", True, "Pelvis to head moves as one, so tops and trousers stay joined.", group="Method"),
        Param("poke_push", "bool", "Push out body parts that poke through", True, group="Method"),
        Param("collide_face", "bool", "Collide collars with the face's neck", True, "Needs the face file.", group="Method"),
        Param("neck_rigid", "bool", "Collars keep their size", False, "Never stretch the collar along a longer neck.", group="Method"),
        Param("joint_fix", "bool", "Fix CC joints from the skin weights", False, "For CC rigs that don't sit in their mesh (Isa: elbows 10 cm off).", group="Method"),
        Param("joint_list", "text", "Joints to fix", "CC_Base_L_Forearm,CC_Base_R_Forearm", "Comma-separated CC bones, or all.", group="Method", advanced=True),
        Param("layers", "order", "Layers (inner to outer)", [], "Inner layers never come out through outer ones, e.g. shirt, tie, waistcoat, jacket.", source="cc", advanced=True),
        Param("no_collide", "bool", "No collision pushes at all", False, advanced=True),
        Param("arm_tubes", "bool", "Re-centre and widen sleeves", False, advanced=True),
        Param("seam_weld_cm", "float", "Weld seam gaps up to", 0.0, "Closes gaps between separate cloth pieces.", lo=0, hi=5, step=0.1, suffix=" cm", advanced=True),
        Param("extra_mm", "float", "Extra offset from skin", 0.0, lo=0, hi=20, step=0.5, suffix=" mm", advanced=True),
        Param("make_mask", "bool", "Make the hidden body + mask", True, group="Hidden body"),
        Param("mask_ray_cm", "float", "Wide cloth reach", 0.0, "Hide skin with cloth straight over it within this distance (wide trousers, robes).", lo=0, hi=40, step=1, suffix=" cm", group="Hidden body"),
        Param("mask_below_cm", "float", "Hide everything below", 0.0, "Long robes: nothing below this height is seen.", lo=0, hi=60, step=1, suffix=" cm", group="Hidden body"),
        Param("mask_grow_cm", "float", "Close seam gaps", 2.0, lo=0, hi=6, step=0.5, suffix=" cm", group="Hidden body"),
        Param("renders", "bool", "Check pictures", True, advanced=True),
    ] + COMMON_TAIL, run_transfer,
        presets={"Tailored suit (Luigj recipe)": dict(bone_only=True, torso_rigid=True, poke_push=True, collide_face=True, joint_fix=False, mask_grow_cm=2.0, mask_ray_cm=0.0),
                 "Folk outfit, bad CC rig (Isa recipe)": dict(bone_only=True, torso_rigid=True, poke_push=True, collide_face=True, joint_fix=True,
                                                             joint_list="CC_Base_L_Forearm,CC_Base_R_Forearm", mask_ray_cm=20.0, mask_grow_cm=2.0),
                 "Reshape to the new body": dict(bone_only=False, torso_rigid=False, poke_push=True, collide_face=True)}),
    "hat": Op("hat", "Hat", "Qeleshe, fez, cap, women's hats: uniform scale, seated on the hat line", "hat", [
        Param("hat", "file", "Hat", "", "The hat on its own, or a full character file (then pick its material).", GARMENT_FILT, required=True),
        Param("hat_mats", "materials", "Hat materials", [], "Only these slots of the hat file. Empty = the whole file.", source="hat"),
        Param("face", "file", "Face", "", "MetaHuman face FBX.", FBX_FILT, role="face", required=True),
        Param("body", "file", "Body", "", "Body FBX (for the skeleton).", FBX_FILT, role="body", required=True),
        Param("hair", "file", "Hair", "", "Optional hair mesh the hat must clear (e.g. MetaHuman hair cards).", MESH_FILT, role="hair"),
        Param("mode", "choice", "Mode", "auto", "transfer keeps exactly how it sat on its source head; seat places it on the hat line.", choices=("auto", "transfer", "seat")),
        Param("source_head", "file", "Source head", "", "Transfer: the head the hat was made on (often the same file as the hat).", GARMENT_FILT),
        Param("source_head_mats", "materials", "Source head materials", [], "e.g. Std_Skin_Head.", source="source_head"),
        Param("margin_mm", "float", "Margin to the scalp", 3.0, lo=0, hi=15, step=0.5, suffix=" mm"),
        Param("hair_margin_mm", "float", "Margin to the hair", 2.0, lo=0, hi=15, step=0.5, suffix=" mm", advanced=True),
        Param("hat_front", "text", "Hat front direction", "0,-1,0", "x,y,z in the hat file (seat mode).", advanced=True),
        Param("renders", "bool", "Check pictures", True, advanced=True),
    ] + COMMON_TAIL, run_hat,
        presets={"Seat on the hat line": dict(mode="seat"), "Keep it as on its source head (Isa qeleshe)": dict(mode="transfer", source_head_mats=["Std_Skin_Head"])}),
    "shoes": Op("shoes", "Rigid shoes", "Re-fit a garment's shoes as stiff pieces on the feet, hem into the shoe", "shoe", [
        Param("run", "dir", "Fit result folder", "", "The output folder of an AI garment fit (has debug_fit.npz).", required=True),
        Param("body", "file", "Body", "", "The same body FBX the garment was fitted on.", FBX_FILT, role="body", required=True),
        Param("collar_cm", "float", "Shoe height", 7.0, "Everything below this height is shoe.", lo=2, hi=20, step=0.5, suffix=" cm"),
        Param("room_len_cm", "float", "Room at the toes", 2.5, lo=0, hi=6, step=0.1, suffix=" cm", advanced=True),
        Param("room_w_cm", "float", "Room across the foot", 1.2, lo=0, hi=4, step=0.1, suffix=" cm", advanced=True),
        Param("make_mask", "bool", "Make the hidden body + mask", True, group="Hidden body"),
        Param("mask_ray_cm", "float", "Wide cloth reach", 20.0, lo=0, hi=40, step=1, suffix=" cm", group="Hidden body"),
        Param("mask_below_cm", "float", "Hide everything below", 22.0, lo=0, hi=60, step=1, suffix=" cm", group="Hidden body"),
        Param("mask_grow_cm", "float", "Close seam gaps", 2.0, lo=0, hi=6, step=0.5, suffix=" cm", group="Hidden body"),
        Param("renders", "bool", "Check pictures", True, advanced=True),
    ] + COMMON_TAIL, run_shoes,
        presets={"Cassock (Dom recipe)": dict(collar_cm=5.0, mask_ray_cm=20.0, mask_below_cm=22.0, mask_grow_cm=2.0),
                 "Trousers": dict(collar_cm=7.0, mask_ray_cm=0.0, mask_below_cm=0.0, mask_grow_cm=2.0)}),
    "mask": Op("mask", "Hidden body", "Body mask for any set of outfit pieces (layers, hats, shoes)", "mask", [
        Param("body", "file", "Body", "", "Body FBX.", FBX_FILT, role="body", required=True),
        Param("outfits", "files", "Outfit pieces", [], "Every piece the character wears (FBX on the body's skeleton).", FBX_FILT, required=True),
        Param("ray_cm", "float", "Wide cloth reach", 0.0, "Wide trousers, robes: hide skin with cloth straight over it within this distance.", lo=0, hi=40, step=1, suffix=" cm"),
        Param("below_cm", "float", "Hide everything below", 0.0, "Long robes over shoes.", lo=0, hi=60, step=1, suffix=" cm"),
        Param("grow_cm", "float", "Close seam gaps", 2.0, lo=0, hi=6, step=0.5, suffix=" cm"),
        Param("feet_in_shoes", "bool", "Hide the feet (shoes)", True),
        Param("poke_depth_cm", "float", "Poke-through depth", 3.0, lo=0.5, hi=6, step=0.5, suffix=" cm", advanced=True),
        Param("renders", "bool", "Check pictures", True, advanced=True),
    ] + COMMON_TAIL, run_mask,
        presets={"Suit": dict(ray_cm=0.0, below_cm=0.0, grow_cm=2.0), "Folk / wide trousers (Isa)": dict(ray_cm=20.0, grow_cm=2.0),
                 "Cassock / robe (Dom)": dict(ray_cm=20.0, below_cm=22.0, grow_cm=2.0)}),
}


def run_op(op_id, params, ctx: Ctx):
    """Run one operation; never raises (errors come back in the result)."""
    import traceback
    from garmentfit.ops.base import Cancelled, write_manifest
    op = OPS[op_id]; p = dict(op.defaults()); p.update(params or {})
    t0 = time.time()
    probs = op.validate(p)
    if probs:
        return result(False, error=" ".join(probs))
    try:
        r = op.run(p, ctx)
    except Cancelled:
        return result(False, error="Cancelled.")
    except Exception as e:  # noqa: BLE001
        ctx.log(traceback.format_exc())
        r = result(False, error="%s: %s" % (type(e).__name__, e))
    r["seconds"] = round(time.time() - t0, 1)
    if r.get("out_dir"):
        write_manifest(r["out_dir"], op_id, p, r, r["seconds"])
    return r
