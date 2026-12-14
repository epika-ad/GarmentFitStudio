"""GarmentFit Studio 2: operation declarations, character library, recipes, command line, Unreal script, job runner.
Fast tests run without test data; the ones marked slow run real transfers on the synced characters."""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
WORK = os.path.normpath(os.path.join(ROOT, "..", "Handover_2026-11-10", "work"))


def test_ops_declarations_are_consistent():
    from garmentfit.ops import OPS
    kinds = {"file", "files", "dir", "bool", "float", "int", "choice", "text", "materials", "order"}
    for op in OPS.values():
        keys = [p.key for p in op.params]
        assert len(keys) == len(set(keys)), op.id
        assert "out" in keys and "name" in keys
        for p in op.params:
            assert p.kind in kinds, (op.id, p.key)
            assert p.role in ("", "body", "face", "hair", "cc"), (op.id, p.key)
            if p.kind in ("materials", "order"):
                assert p.source in keys, (op.id, p.key)
            if p.kind == "choice":
                assert str(p.default) in p.choices, (op.id, p.key)
        for name, pr in op.presets.items():
            assert set(pr) <= set(keys), (op.id, name, set(pr) - set(keys))


def test_validate_reports_missing_inputs(tmp_path):
    from garmentfit.ops import OPS
    op = OPS["transfer"]; p = op.defaults()
    probs = op.validate(p)
    assert any("CC character" in x for x in probs) and any("Body" in x for x in probs)
    p.update(cc=str(tmp_path / "nope.fbx"), body=str(tmp_path / "nope2.fbx"), out=str(tmp_path))
    assert all("not found" in x for x in op.validate(p))


def test_run_op_never_raises(tmp_path):
    from garmentfit.ops import run_op
    from garmentfit.ops.base import Ctx
    bad = tmp_path / "x.fbx"; bad.write_bytes(b"not an fbx")
    r = run_op("hat", dict(hat=str(bad), face=str(bad), body=str(bad), out=str(tmp_path / "o")), Ctx(lambda m: None))
    assert r["error"] and not r["ok"]


def test_library_relative_paths(tmp_path):
    from garmentfit.library import Library
    repo = tmp_path / "repo"; (repo / "Tools" / "App").mkdir(parents=True); (repo / "AGENTS.md").write_text("x")
    body = repo / "work" / "b.fbx"; body.parent.mkdir(); body.write_bytes(b"x")
    L = Library(str(repo / "Tools" / "App" / "characters.json"))
    L.upsert(dict(name="A", body=str(body), face=str(tmp_path / "outside.fbx")))
    raw = json.load(open(L.path, encoding="utf-8"))["characters"][0]
    assert raw["body"] == "../../work/b.fbx"                       # inside the repo: relative
    assert os.path.isabs(raw["face"])                              # outside: absolute
    assert os.path.normcase(Library(L.path).files("A")["body"]) == os.path.normcase(str(body))
    assert Library(L.path).check("A") == [("face", os.path.normpath(str(tmp_path / "outside.fbx")))]
    L.upsert(dict(name="B", body=str(body)), old_name="A")
    assert Library(L.path).names() == ["B"]


def test_shared_library_has_the_heroes():
    from garmentfit.library import Library
    L = Library(os.path.join(ROOT, "characters.json"))
    for n in ("Luigj Gurakuqi", "Isa Boletini", "Dom Kacorri"):
        assert L.get(n), n


def test_presets_builtin_and_saved(tmp_path):
    from garmentfit.library import Library
    from garmentfit.presets import Presets, all_presets
    L = Library(str(tmp_path / "characters.json"))
    P = Presets(L)
    d = P.get("fit", "Cassock / long robe (Dom recipe)")
    assert d["margin_mm"] == 4.0 and d["collar"] == "keep" and d["type"] == "dress" and "garment" not in d
    P.save("fit", "Mine", {"margin_mm": 6.0})
    assert all_presets(L, "fit")["Mine"] == {"margin_mm": 6.0}


def test_guess_materials_cc():
    from garmentfit.ops.transfer import guess_materials
    names = ["Std_Skin_Head", "Std_Skin_Body", "Std_Nails", "Std_Eye_L", "Std_Cornea_R", "Std_Upper_Teeth", "Std_Eyelash", "FS_Shirt", "Jacket",
             "Hair_Transparency", "Material_001"]
    skin, cloth = guess_materials(names)
    assert skin == ["Std_Skin_Head", "Std_Skin_Body", "Std_Nails"]
    assert cloth == ["FS_Shirt", "Jacket", "Material_001"]


def test_gfit_cli_help_and_lists():
    env = dict(os.environ, PYTHONPATH=ROOT)
    r = subprocess.run([sys.executable, "-m", "garmentfit.gfit", "transfer", "--help"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "--bone-only" in r.stdout and "--character" in r.stdout
    r = subprocess.run([sys.executable, "-m", "garmentfit.gfit", "recipes", "mask"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert "Cassock / robe (Dom)" in r.stdout
    r = subprocess.run([sys.executable, "-m", "garmentfit.gfit", "fit", "--character", "Nobody", "--out", "x"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and "No character" in r.stderr


def test_unreal_script_is_valid_python(tmp_path):
    from garmentfit import unreal_bridge as ub
    fbx = tmp_path / "suit.fbx"; fbx.write_bytes(b"x"); hb = tmp_path / "suit_body_hidden.fbx"; hb.write_bytes(b"x")
    tex = tmp_path / "textures"; tex.mkdir(); (tex / "suit_D.png").write_bytes(b"x"); (tex / "suit_N.png").write_bytes(b"x")
    res = dict(out_dir=str(tmp_path), view=[dict(path=str(hb), role="body"), dict(path=str(tmp_path / "elsewhere_face.fbx"), role="face"),
                                            dict(path=str(fbx), role="cloth", texture=str(tex / "suit_D.png"))])
    path, job = ub.write_import_script(res, dict(ue_skeleton_mesh="/Game/X/SKM", ue_folder="/Game/X/Outfit"), "Suit", attach=True)
    compile(open(path, encoding="utf-8").read(), path, "exec")
    roles = [i["role"] for i in job["items"]]
    assert roles == ["body", "cloth"]
    assert set(job["items"][1]["textures"]) == {"diffuse", "normal"}
    assert ub.console_command(path).startswith('py "')


def test_remote_execution_absent_is_reported():
    from garmentfit import unreal_bridge as ub
    nodes, chan = ub.find_editors(timeout=0.3)
    if chan:
        chan[0].close()
    assert isinstance(nodes, list)


@pytest.mark.slow
def test_job_runner_transfer_matches_approved_luigj(tmp_path):
    """The CC outfit tool, run as a job in its own process, reproduces Luigj's approved outfit exactly."""
    import time
    import numpy as np
    from garmentfit.io import worker
    from garmentfit.jobs import Job
    cc = os.path.join(WORK, "mh_luigj", "luigj.fbx"); approved = os.path.join(WORK, "mh_luigj2", "luigj_outfit_final.fbx")
    if not os.path.isfile(cc) or not os.path.isfile(approved):
        pytest.skip("Luigj work files missing")
    p = dict(cc=cc, body=os.path.join(WORK, "mh_luigj2", "final_body.fbx"), face=os.path.join(WORK, "mh_luigj2", "final_face.fbx"),
             skin_mats="Std_Skin_Head,Std_Skin_Body,Std_Skin_Arm,Std_Skin_Leg,Std_Nails".split(","),
             cloth_mats="TT_color,FS_Shirt,FS_Tie,FS_waistcoat,Jacket,Material_001,Material_002,Material_003,Material_004,Material_005".split(","),
             mask_grow_cm=0.0, renders=False, out=str(tmp_path), name="L")
    j = Job("transfer", p, "t"); j.start(); t = time.time()
    while j.state == "running" and time.time() - t < 600:
        j.poll(); time.sleep(0.2)
    assert j.state == "done", j.result
    assert j.result["ok"] and len(j.result["gates"]) == 6
    a = worker.call("load_body", os.path.join(str(tmp_path), "L", "L_outfit.fbx")); b = worker.call("load_body", approved)
    assert a.verts.shape == b.verts.shape and np.abs(a.verts - b.verts).max() < 1e-6
    assert os.path.isfile(os.path.join(str(tmp_path), "L", "job.json"))


def test_quick_detect():
    from garmentfit.quick import detect
    assert detect(dict(cc_skeleton=True, height_cm=180))["tool"] == "transfer"
    assert detect(dict(cc_skeleton=False, height_cm=22))["tool"] == "hat"
    d = detect(dict(cc_skeleton=False, height_cm=175, tris=300000))
    assert d["tool"] == "fit" and d["recipe"] == "Default"


def test_quick_params_use_character_and_recipe(tmp_path):
    from garmentfit.library import Library
    from garmentfit.presets import Presets
    from garmentfit.quick import params_for
    L = Library(os.path.join(ROOT, "characters.json")); P = Presets(L)
    p = params_for("fit", "C:/x/robe.fbx", "Dom Kacorri", L, P, str(tmp_path), recipe="Cassock / long robe (Dom recipe)")
    assert p["garment"] == "C:/x/robe.fbx" and p["body"] == L.files("Dom Kacorri")["body"] and p["margin_mm"] == 4.0
    assert p["out"].endswith("Dom_Kacorri") and p["_character"] == "Dom Kacorri" and p["name"] == "robe"


def test_claude_prompt_is_safe_for_the_terminal():
    from garmentfit.claude_link import claude_prompt
    from garmentfit.jobs import Job
    j = Job("fit", {}, 'Fit "x" & y'); j.state = "done"
    j.result = dict(summary="13 of 16 pass", out_dir="C:/o", gates=[dict(id="G4", name="Leg skin <uncovered>", value=1.2, unit="%", limit="< 0.2 %", ok=False)])
    s = claude_prompt(j)
    assert not any(c in s for c in '"&|<>^%;\n') and "G4" in s and "C:/o" in s and "garmentfit MCP" in s


def test_mcp_config_merges(tmp_path):
    from garmentfit.claude_link import ensure_mcp_config
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}}))
    assert ensure_mcp_config(str(tmp_path))
    d = json.load(open(tmp_path / ".mcp.json"))
    assert set(d["mcpServers"]) == {"other", "garmentfit"} and d["mcpServers"]["garmentfit"]["args"][-1] == "mcp"
    assert ensure_mcp_config(str(tmp_path)) == ""                      # already there: unchanged


def test_mcp_server_handshake_and_tools():
    env = dict(os.environ, PYTHONPATH=ROOT)
    p = subprocess.Popen([sys.executable, "-m", "garmentfit.gfit", "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=ROOT, env=env)
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "characters", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "hat", "arguments": {"out": "x"}}},
            {"jsonrpc": "2.0", "id": 5, "method": "nope"}]
    out, _ = p.communicate("".join(json.dumps(m) + "\n" for m in msgs).encode(), timeout=120)
    rs = {r["id"]: r for r in (json.loads(l) for l in out.decode().splitlines() if l.strip())}
    assert rs[1]["result"]["serverInfo"]["name"] == "garmentfit"
    names = [t["name"] for t in rs[2]["result"]["tools"]]
    assert {"quick_fit", "fit_ai_garment", "cc_outfit", "hat", "rigid_shoes", "hidden_body", "job_pictures", "unreal_import"} <= set(names)
    for t in rs[2]["result"]["tools"]:
        assert t["inputSchema"]["type"] == "object"
    assert "Luigj Gurakuqi" in rs[3]["result"]["content"][0]["text"]
    assert rs[4]["result"]["isError"] and "required" in rs[4]["result"]["content"][0]["text"]
    assert rs[5]["error"]["code"] == -32601
