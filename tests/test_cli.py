"""CLI and trial behaviour, with a throw-away APPDATA so the real trial state is untouched."""
import glob, json, os, subprocess, sys
import pytest
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from test_core import BODY, FACE  # noqa: E402


def _cli(args, appdata):
    env = dict(os.environ, APPDATA=str(appdata), PYTHONPATH=ROOT)
    return subprocess.run([sys.executable, "-m", "garmentfit.cli"] + args, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)


def test_cli_bad_input_exit_2(tmp_path):
    bad = tmp_path / "x.fbx"; bad.write_bytes(b"nope")
    r = _cli(["--garment", str(bad), "--body", BODY, "--out", str(tmp_path / "o"), "--quiet", "--no-renders"], tmp_path / "ad")
    assert r.returncode == 2, r.stdout + r.stderr
    assert json.load(open(tmp_path / "o" / "summary.json"))[0]["error"]


def test_keygen_and_activation(tmp_path):
    env = dict(os.environ, APPDATA=str(tmp_path))
    k = subprocess.run([sys.executable, "tools/keygen.py", "a@b.c"], cwd=ROOT, capture_output=True, text=True, env=env).stdout.strip()
    code = "import garmentfit.license as l; print(l.status()[0]); print(l.activate(%r)[0]); print(l.status()[0])" % k
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env=env).stdout.split()
    assert out == ["False", "True", "True"]


def test_trial_counts_down_and_tamper_is_rejected(tmp_path):
    env = dict(os.environ, APPDATA=str(tmp_path))
    code = ("import garmentfit.license as l\nfor _ in range(3): l.count_export()\nprint(l.status()[2])\n"
            "import json,os; p=os.path.join(os.environ['APPDATA'],'GarmentFitStudio','state.json'); d=json.load(open(p)); d['d']['exports']=0; json.dump(d,open(p,'w'))\n"
            "print(l.status()[2])")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env=env)
    assert out.stdout.split() == ["0", "0"], out.stderr


@pytest.mark.slow
def test_cli_fits_dapper_don(tmp_path):
    g = glob.glob(os.path.join(ROOT, "testdata", "unpacked", "G03*", "**", "*.fbx"), recursive=True)
    if not g:
        pytest.skip("test data missing")
    r = _cli(["--garment", g[0], "--body", BODY, "--face", FACE, "--out", str(tmp_path / "o"), "--quiet"], tmp_path / "ad")
    assert r.returncode == 0, r.stdout + r.stderr
    s = json.load(open(tmp_path / "o" / "summary.json"))[0]
    assert s["ok"] and os.path.exists(s["fbx"])
