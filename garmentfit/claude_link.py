"""Link to Claude Code (the CLI): the project's .mcp.json entry for the GarmentFit MCP server, and the first message about a job."""
from __future__ import annotations

import json
import os

SERVER = "garmentfit"
EXE_REL = "Tools/GarmentFitStudio/dist/GarmentFitStudio/gfit.exe"


def server_entry(root):
    """The .mcp.json entry: the built gfit.exe when it exists (no Python needed), else the source with the project's venv."""
    if os.path.isfile(os.path.join(root, EXE_REL)):
        return {"type": "stdio", "command": EXE_REL, "args": ["mcp"]}
    return {"type": "stdio", "command": "Tools/GarmentFitStudio/.venv/Scripts/python.exe", "args": ["-m", "garmentfit.gfit", "mcp"],
            "env": {"PYTHONPATH": "Tools/GarmentFitStudio"}}


def ensure_mcp_config(root):
    """Add the garmentfit server to <repo>/.mcp.json (other servers in it are kept). Returns a short note when the file changed."""
    p = os.path.join(root, ".mcp.json")
    try:
        data = json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    servers = data.setdefault("mcpServers", {})
    want = server_entry(root)
    if servers.get(SERVER) == want:
        return ""
    servers[SERVER] = want
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return "GarmentFit tools added to .mcp.json"


def _clean(text):
    # the message goes through cmd and Windows Terminal: keep it free of their special characters
    for a, b in (('"', "'"), ("%", " percent"), ("&", "and"), ("|", "/"), ("<", "under "), (">", "over "), ("^", ""), (";", ","), ("\n", " ")):
        text = text.replace(a, b)
    return text


def claude_prompt(job):
    r = job.result or {}
    parts = ["GarmentFit Studio job: %s." % job.title]
    if job.state in ("queued", "running"):
        parts.append("It is still %s." % job.state)
    elif r.get("error"):
        parts.append("It failed: %s." % r["error"][:300])
    else:
        parts.append("Result: %s." % r.get("summary", ""))
        bad = [g for g in r.get("gates", []) if not g.get("ok")]
        if bad:
            parts.append("Failed checks: " + ", ".join("%s %s (%s %s, limit %s)" % (g.get("id", ""), g["name"], g["value"], g.get("unit", ""), g.get("limit", "")) for g in bad[:6]) + ".")
    if r.get("out_dir"):
        parts.append("Result folder: %s." % r["out_dir"])
    parts.append("Use the garmentfit MCP tools: look at the check pictures (job_pictures), tell me what looks wrong, and if something needs fixing, re-run the job "
                 "with better settings and show me the new pictures.")
    return _clean(" ".join(parts))
