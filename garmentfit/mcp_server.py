"""GarmentFit MCP server for Claude Code (stdio, JSON-RPC 2.0, one message per line).

  gfit mcp          (registered for this repository in .mcp.json, so `claude` started in the repo has the tools)

Every fitting tool of the app is a tool here, with the same options, plus the character library, recipes, check pictures (returned as
images, so Claude can look at the fit), the app's job history, Unreal import and "show it in the app". Jobs run in their own processes
exactly like in the app, and are added to the app's Jobs history.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time

PROTOCOL = "2025-06-18"
INSTRUCTIONS = """GarmentFit Studio fits clothes onto the game's rigged characters (MetaHumans) and writes skinned FBX files for Unreal.
Typical use: `characters` to see who exists, then `quick_fit` with a garment file and character names (it picks the tool and recipe),
or a specific tool (`fit_ai_garment`, `cc_outfit`, `hat`, `rigid_shoes`, `hidden_body`) for full control. Every run returns quality
gates and check pictures; look at the pictures (`job_pictures` for more views) before saying a fit is good. `unreal_import` writes the
import script for a result; `show_in_app` opens a result in the app's 3D viewer for the user."""

TOOL_NAMES = {"fit": "fit_ai_garment", "transfer": "cc_outfit", "hat": "hat", "shoes": "rigid_shoes", "mask": "hidden_body"}


# ------------------------------------------------------------------------------------------------------------ plumbing
class Server:
    def __init__(self):
        # the protocol owns stdout: everything else (our logs, child processes, native libraries) goes to stderr
        self.out = os.fdopen(os.dup(1), "wb", buffering=0)
        os.dup2(2, 1); sys.stdout = sys.stderr
        try:
            import ctypes
            k = ctypes.windll.kernel32; k.SetStdHandle(-11, k.GetStdHandle(-12))
        except Exception:  # noqa: BLE001
            pass

    def send(self, msg):
        self.out.write((json.dumps(msg, default=str) + "\n").encode("utf-8"))

    def reply(self, mid, result=None, error=None):
        m = {"jsonrpc": "2.0", "id": mid}
        if error is not None:
            m["error"] = error
        else:
            m["result"] = result
        self.send(m)

    def progress(self, token, frac, message):
        if token is not None:
            self.send({"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progressToken": token, "progress": round(float(frac), 3), "total": 1.0, "message": message}})

    def serve(self):
        for line in sys.stdin.buffer:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line.decode("utf-8"))
            except ValueError:
                self.send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}); continue
            for m in (msg if isinstance(msg, list) else [msg]):
                self.handle(m)

    def handle(self, m):
        method, mid, params = m.get("method"), m.get("id"), m.get("params") or {}
        if method is None:
            return                                           # a response to something we never send
        try:
            if method == "initialize":
                from garmentfit import __version__
                self.reply(mid, {"protocolVersion": params.get("protocolVersion") or PROTOCOL, "capabilities": {"tools": {"listChanged": False}},
                                 "serverInfo": {"name": "garmentfit", "title": "GarmentFit Studio", "version": __version__}, "instructions": INSTRUCTIONS})
            elif method == "ping":
                self.reply(mid, {})
            elif method == "tools/list":
                self.reply(mid, {"tools": tool_list()})
            elif method == "tools/call":
                token = (params.get("_meta") or {}).get("progressToken")
                content, is_error = call_tool(params.get("name"), params.get("arguments") or {}, lambda f, msg: self.progress(token, f, msg))
                self.reply(mid, {"content": content, "isError": is_error})
            elif mid is not None and not method.startswith("notifications/"):
                self.reply(mid, error={"code": -32601, "message": "Method not found: %s" % method})
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            if mid is not None:
                self.reply(mid, {"content": [text("Error: %s: %s" % (type(e).__name__, e))], "isError": True})


def text(s):
    return {"type": "text", "text": s if isinstance(s, str) else json.dumps(s, indent=1, default=str)}


def image(path, max_w=1500):
    import cv2
    import numpy as np
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return None
    if im.shape[1] > max_w:
        im = cv2.resize(im, (max_w, int(im.shape[0] * max_w / im.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 86])
    return {"type": "image", "data": base64.b64encode(buf.tobytes()).decode("ascii"), "mimeType": "image/jpeg"} if ok else None


# ------------------------------------------------------------------------------------------------------------- tools
def _schema(p):
    k = p.kind; d = {"description": (p.label + (". " + p.help if p.help else ""))}
    if k in ("file", "dir", "text"):
        d["type"] = "string"
    elif k in ("files", "materials", "order"):
        d.update(type="array", items={"type": "string"})
    elif k == "bool":
        d["type"] = "boolean"
    elif k == "float":
        d["type"] = "number"
    elif k == "int":
        d["type"] = "integer"
    elif k == "choice":
        d.update(type="string", enum=list(p.choices))
    if p.default not in (None, "", []):
        d["default"] = p.default
    return d


def tool_list():
    from garmentfit.ops import OPS
    T = [
        {"name": "characters", "description": "The character library: every character's body, face, hair and Character Creator files, Unreal paths and notes.",
         "inputSchema": {"type": "object", "properties": {}}},
        {"name": "describe", "description": "What a 3D file holds: material slots, triangles, height, skeleton (Character Creator or Unreal), textures found next to it.",
         "inputSchema": {"type": "object", "properties": {"file": {"type": "string"}}, "required": ["file"]}},
        {"name": "recipes", "description": "The recipes (saved settings) of a tool, with their values.",
         "inputSchema": {"type": "object", "properties": {"tool": {"type": "string", "enum": list(TOOL_NAMES.values())}}, "required": ["tool"]}},
        {"name": "quick_fit", "description": "Fit one garment file onto one or more characters, choosing the tool and recipe like the app's Quick fit: a Character Creator export "
                                             "goes to cc_outfit, an object under 50 cm to hat, anything else to fit_ai_garment. Returns gates and the main check picture of each.",
         "inputSchema": {"type": "object", "properties": {
             "file": {"type": "string", "description": "The garment (FBX, GLB, OBJ)."},
             "characters": {"type": "array", "items": {"type": "string"}, "description": "Character names from `characters`."},
             "tool": {"type": "string", "enum": ["fit_ai_garment", "cc_outfit", "hat"], "description": "Override the detected tool."},
             "recipe": {"type": "string", "description": "Override the recipe."},
             "out": {"type": "string", "description": "Output folder (default: the app's output folder, one sub-folder per character)."}},
             "required": ["file", "characters"]}},
    ]
    for op_id, name in TOOL_NAMES.items():
        op = OPS[op_id]
        props = {"character": {"type": "string", "description": "Fill the body / face / hair / CC files from this character."},
                 "recipe": {"type": "string", "description": "Start from this recipe: " + "; ".join(op.presets)}}
        for p in op.params:
            props[p.key] = _schema(p)
        T.append({"name": name, "description": "%s: %s. Returns the quality gates, output files and the main check picture." % (op.title, op.subtitle),
                  "inputSchema": {"type": "object", "properties": props}})
    T += [
        {"name": "job_pictures", "description": "Check pictures of a result folder as images (rest, collar, head, feet, poses...). Look at them before judging a fit.",
         "inputSchema": {"type": "object", "properties": {"folder": {"type": "string", "description": "A job's result folder."},
                                                          "views": {"type": "array", "items": {"type": "string"}, "description": "Which pictures (file names without .png); default all."}},
                         "required": ["folder"]}},
        {"name": "history", "description": "Recent jobs run in the app or here: tool, character, state, summary, failed gates, result folder.",
         "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer", "default": 15}}}},
        {"name": "unreal_import", "description": "Write the Unreal import script for a result (meshes onto the character's skeleton, material from the textures, "
                                                 "optionally attached to the character's Blueprint). send=true runs it in a running editor with Python remote execution on.",
         "inputSchema": {"type": "object", "properties": {"folder": {"type": "string"}, "character": {"type": "string"}, "asset_name": {"type": "string"},
                                                          "ue_folder": {"type": "string"}, "attach": {"type": "boolean", "default": False},
                                                          "send": {"type": "boolean", "default": False}}, "required": ["folder", "character"]}},
        {"name": "show_in_app", "description": "Open a result (or 3D files) in GarmentFit Studio's 3D viewer on the user's screen.",
         "inputSchema": {"type": "object", "properties": {"folder": {"type": "string"}, "files": {"type": "array", "items": {"type": "string"}}}}},
    ]
    return T


def _lib():
    from garmentfit.library import Library
    return Library()


def _out_root():
    try:
        from PySide6 import QtCore
        v = QtCore.QSettings("GarmentFitStudio", "GarmentFitStudio2").value("out_root", "", str)
        if v:
            return v
    except Exception:  # noqa: BLE001
        pass
    from garmentfit.library import app_root
    return os.path.join(app_root(), "output")


def run_job(op_id, p, title, prog):
    """Run one operation in its own process (like the app) and add it to the app's history."""
    from garmentfit.jobs import Job, add_to_history
    j = Job(op_id, p, title); j.start(); last = None
    while j.state == "running":
        j.poll()
        if (j.progress, j.message) != last:
            last = (j.progress, j.message); prog(j.progress, "%s: %s" % (p.get("_character") or title, j.message))
        time.sleep(0.25)
    add_to_history(j)
    return j


def summarize(j, with_picture=True):
    r = j.result or {}
    d = {"job": j.title, "state": j.state, "seconds": round(j.elapsed(), 1)}
    if r.get("error"):
        d["error"] = r["error"]
    else:
        d["summary"] = r.get("summary"); d["all_checks_pass"] = bool(r.get("ok"))
        d["failed_gates"] = [{k: g.get(k) for k in ("id", "name", "value", "unit", "limit")} for g in r.get("gates", []) if not g.get("ok")]
        d["gates_passed"] = "%d of %d" % (sum(1 for g in r.get("gates", []) if g.get("ok")), len(r.get("gates", [])))
        d["folder"] = r.get("out_dir"); d["outputs"] = {o["label"]: o["path"] for o in r.get("outputs", [])}
        d["pictures"] = r.get("renders", {})
    content = [text(d)]
    ren = r.get("renders") or {}
    if with_picture and ren:
        key = r.get("focus") if r.get("focus") in ren else next(iter(ren))
        im = image(ren[key])
        if im:
            content += [text("Check picture: %s" % key), im]
    return content, bool(r.get("error"))


def call_tool(name, a, prog):
    from garmentfit.ops import OPS
    from garmentfit.presets import Presets
    if name == "characters":
        L = _lib()
        return [text({"library": L.path, "characters": [dict(L.get(n), files=L.files(n), missing=[r for r, _ in L.check(n)]) for n in L.names()]})], False
    if name == "describe":
        from garmentfit.io import worker
        return [text(worker.call("describe", a["file"]))], False
    if name == "recipes":
        op_id = {v: k for k, v in TOOL_NAMES.items()}[a["tool"]]; P = Presets(_lib())
        return [text({n: P.get(op_id, n) for n in P.names(op_id)})], False
    if name == "quick_fit":
        from garmentfit.io import worker
        from garmentfit.quick import detect, params_for
        L = _lib(); P = Presets(L)
        info = worker.call("describe", a["file"]); det = detect(info)
        op_id = {v: k for k, v in TOOL_NAMES.items()}.get(a.get("tool"), det["tool"]); recipe = a.get("recipe") or (det["recipe"] if op_id == det["tool"] else None)
        content = [text({"detected": det, "tool": TOOL_NAMES[op_id], "recipe": recipe})]; err = False
        for ch in a["characters"]:
            if not L.get(ch):
                content.append(text("No character %r. Characters: %s" % (ch, ", ".join(L.names())))); err = True; continue
            p = params_for(op_id, a["file"], ch, L, P, a.get("out") or _out_root(), recipe=recipe)
            j = run_job(op_id, p, "%s · %s → %s" % (OPS[op_id].title, p["name"], ch), prog)
            c, e = summarize(j); content += c; err = err or e
        return content, err
    if name in TOOL_NAMES.values():
        op_id = {v: k for k, v in TOOL_NAMES.items()}[name]; op = OPS[op_id]; L = _lib()
        p = op.defaults()
        if a.get("recipe"):
            p.update(Presets(L).get(op_id, a["recipe"]))
        if a.get("character"):
            if not L.get(a["character"]):
                return [text("No character %r. Characters: %s" % (a["character"], ", ".join(L.names())))], True
            files = L.files(a["character"])
            for q in op.params:
                if q.role and files.get(q.role):
                    p[q.key] = files[q.role]
            p["_character"] = a["character"]
        for q in op.params:
            if q.key in a:
                p[q.key] = a[q.key]
        if not p.get("out"):
            p["out"] = os.path.join(_out_root(), (a.get("character") or "jobs").replace(" ", "_"))
        probs = op.validate(p)
        if probs:
            return [text("Not started: " + " ".join(probs))], True
        first = next((p.get(k) for k in ("garment", "cc", "hat", "run") if p.get(k)), None) or (p.get("outfits") or [""])[0]
        nm = p.get("name") or os.path.splitext(os.path.basename(str(first).rstrip("/\\")))[0]
        j = run_job(op_id, p, "%s · %s%s" % (op.title, nm, (" → " + a["character"]) if a.get("character") else ""), prog)
        return summarize(j)
    if name == "job_pictures":
        d = os.path.join(a["folder"], "check")
        if not os.path.isdir(d):
            return [text("No check pictures in %s" % a["folder"])], True
        names = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".png"))
        want = a.get("views") or names
        content = []
        for n in want:
            if n in names:
                im = image(os.path.join(d, n + ".png"))
                if im:
                    content += [text(n), im]
        return content or [text("Pictures available: %s" % names)], False
    if name == "history":
        from garmentfit.jobs import load_history
        rows = []
        for j in list(reversed(load_history()))[: int(a.get("limit") or 15)]:
            r = j.result or {}
            rows.append({"job": j.title, "tool": TOOL_NAMES.get(j.op_id, j.op_id), "character": j.params.get("_character"), "state": j.state,
                         "summary": r.get("error") or r.get("summary"), "failed_gates": [g["name"] for g in r.get("gates", []) if not g.get("ok")],
                         "folder": r.get("out_dir"), "finished": time.strftime("%Y-%m-%d %H:%M", time.localtime(j.t1)) if j.t1 else None})
        return [text(rows)], False
    if name == "unreal_import":
        from garmentfit import unreal_bridge as ub
        res = json.load(open(os.path.join(a["folder"], "job.json"), encoding="utf-8"))["result"]
        L = _lib(); c = dict(L.get(a["character"]) or {})
        if a.get("ue_folder"):
            c["ue_folder"] = a["ue_folder"]
        nm = a.get("asset_name") or os.path.basename(a["folder"].rstrip("/\\"))
        path, job = ub.write_import_script(res, c, nm, attach=bool(a.get("attach")))
        d = {"script": path, "paste_in_unreal_output_log_cmd": ub.console_command(path), "imports": [(i["role"], i["asset"]) for i in job["items"]],
             "unreal_folder": job["ue_folder"]}
        if a.get("send"):
            ok, msg = ub.run_in_editor(path); d["sent"] = ok; d["editor_output"] = msg
        return [text(d)], bool(a.get("send")) and not d.get("sent")
    if name == "show_in_app":
        return [text(show_in_app(a.get("folder"), a.get("files")))], False
    return [text("Unknown tool %s" % name)], True


def show_in_app(folder=None, files=None):
    import subprocess
    if getattr(sys, "frozen", False):
        cmd = [os.path.join(os.path.dirname(sys.executable), "GarmentFitStudio.exe")]
    else:
        cmd = [sys.executable.replace("python.exe", "pythonw.exe"), "-m", "garmentfit.app.main"]
    cmd += (["--open-job", folder] if folder else []) + (["--view"] + list(files) if files else [])
    subprocess.Popen(cmd, close_fds=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
    return "Opened in GarmentFit Studio: %s" % (folder or ", ".join(files or []))


def main():
    Server().serve()
    return 0
