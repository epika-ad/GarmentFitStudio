"""Quick fit: from one dropped file and a character, pick the tool and the recipe by themselves.

  Character Creator export (CC_Base skeleton)  -> CC outfit, "Tailored suit (Luigj recipe)"
  small object (under 50 cm tall)              -> Hat, "Seat on the hat line"
  anything else (Meshy, Tripo ...)             -> Fit AI garment, "Default"
"""
from __future__ import annotations

import os

TOOL_LABEL = {"fit": "Fit AI garment", "transfer": "CC outfit", "hat": "Hat"}
FILE_PARAM = {"fit": "garment", "transfer": "cc", "hat": "hat"}


def detect(info: dict) -> dict:
    """info from garmentfit.io.fbx_read.describe. Returns {tool, recipe, why}."""
    h = float(info.get("height_cm") or 0)
    if info.get("cc_skeleton"):
        return dict(tool="transfer", recipe="Tailored suit (Luigj recipe)",
                    why="Character Creator export: the outfit moves onto the character with its exact tailoring.")
    if 0 < h < 50:
        return dict(tool="hat", recipe="Seat on the hat line", why="Small object (%.0f cm tall): fitted as a hat." % h)
    return dict(tool="fit", recipe="Default", why="AI garment (%.0f cm tall, %s triangles): fitted with quality gates." % (h, format(int(info.get("tris") or 0), ",")))


def params_for(tool, path, character, lib, presets, out_root, recipe=None, name=None):
    """Full parameters of a quick job: tool defaults, then the recipe, then the character's files, then the dropped file."""
    from garmentfit.ops import OPS
    op = OPS[tool]; p = op.defaults()
    if recipe and recipe in presets.names(tool):
        p.update(presets.get(tool, recipe))
    files = lib.files(character)
    for q in op.params:
        if q.role and files.get(q.role):
            p[q.key] = files[q.role]
    p[FILE_PARAM[tool]] = path
    if tool == "hat" and p.get("mode") == "transfer" and not p.get("source_head"):
        p["source_head"] = path
    p["out"] = os.path.join(out_root, character.replace(" ", "_"))
    p["name"] = name or os.path.splitext(os.path.basename(path))[0][:48].replace(" ", "_")
    p["_character"] = character
    return p
