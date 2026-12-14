"""End-to-end: the Dapper Don suit (G03) on the MetaHuman male body must pass every quality gate.
The full 12-garment record is produced by tools/run_record.py (slow); this test keeps one garment in every test run."""
import glob
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from test_core import BODY, FACE  # noqa: E402


@pytest.mark.slow
def test_dapper_don_passes_all_gates(tmp_path):
    from garmentfit.pipeline import Options, run
    g = glob.glob(os.path.join(ROOT, "testdata", "unpacked", "G03*", "**", "*.fbx"), recursive=True)
    if not g or not os.path.exists(BODY):
        pytest.skip("test data missing")
    r = run(g[0], BODY, str(tmp_path), Options(), face_path=FACE if os.path.exists(FACE) else None, name="G03", log=lambda m: None)
    assert not r.error, r.error
    failed = [(x["id"], x["name"], x["value"]) for x in r.gates if not x["ok"]]
    assert not failed, failed
    assert os.path.getsize(r.fbx) > 100000
    assert os.path.exists(os.path.join(str(tmp_path), "report.html"))


@pytest.mark.slow
def test_bad_inputs_give_clear_errors(tmp_path):
    from garmentfit.pipeline import Options, run
    p = tmp_path / "broken.fbx"; p.write_bytes(b"this is not an fbx file")
    r = run(str(p), BODY, str(tmp_path / "o"), Options(), log=lambda m: None)
    assert r.error and "FBX" in r.error
    r = run(str(p), str(tmp_path / "missing_body.fbx"), str(tmp_path / "o2"), Options(), log=lambda m: None)
    assert r.error and "not found" in r.error.lower()
