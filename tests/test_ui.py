"""UI smoke tests (offscreen): the window builds with every page, forms round-trip their values, a character fills the files, and
(slow) a real fit runs as a job and shows its gates and check pictures."""
import glob
import os
import sys
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from test_core import BODY, FACE  # noqa: E402


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["APPDATA"] = str(tmp_path_factory.mktemp("appdata"))
    from PySide6 import QtCore, QtWidgets
    QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope, str(tmp_path_factory.mktemp("qs")))
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture()
def win(app):
    from garmentfit.app.main import Main
    w = Main(); w.show(); app.processEvents()
    yield w
    w.jobs.shutdown(); w.close()


def test_window_builds_with_every_page(win):
    from garmentfit.ops import OPS
    assert "GarmentFit" in win.windowTitle()
    for k in list(OPS) + ["home", "queue", "viewer", "library", "settings"]:
        win.go(k); assert win.stack.currentWidget() is win.pages[k]


def test_form_round_trip(win):
    pg = win.pages["transfer"]
    pg.form.set_values(dict(bone_only=False, mask_ray_cm=12.0, joint_list="a,b", name="x"))
    v = pg.form.values()
    assert v["bone_only"] is False and v["mask_ray_cm"] == 12.0 and v["joint_list"] == "a,b" and v["name"] == "x"


def test_character_fills_files(win):
    pg = win.pages["transfer"]
    name = "Luigj Gurakuqi"
    if not win.lib.get(name):
        pytest.skip("library without Luigj")
    pg.char.setCurrentText(name); pg.apply_character(name)
    v = pg.form.values(); f = win.lib.files(name)
    assert v["body"] == f["body"] and v["face"] == f["face"] and v["cc"] == f["cc"]


def test_recipe_applies(win):
    pg = win.pages["fit"]
    pg.preset.setCurrentText("Cassock / long robe (Dom recipe)"); pg.apply_preset()
    v = pg.form.values()
    assert v["type"] == "dress" and v["margin_mm"] == 4.0 and v["collar"] == "keep"


def test_run_refuses_missing_inputs(win):
    pg = win.pages["hat"]
    pg.form.set_values(dict(hat="", face="", body=""))
    assert pg.submit() is None and "required" in pg.problems.text()


@pytest.mark.slow
def test_ui_full_fit_job(win, app, tmp_path):
    g = glob.glob(os.path.join(ROOT, "testdata", "unpacked", "G03*", "**", "*.fbx"), recursive=True)[0]
    pg = win.pages["fit"]; win.go("fit")
    pg.form.set_values(dict(garment=g, body=BODY, face=FACE, out=str(tmp_path), name="g03"))
    j = pg.submit(); assert j is not None
    t = time.time()
    while j.state in ("queued", "running") and time.time() - t < 900:
        app.processEvents(); time.sleep(0.05)
    assert j.state == "done", j.result
    assert pg.result.table.rowCount() >= 12 and pg.result.views.count() >= 3
    assert pg.result.b3d.isEnabled()
    win.open_in_3d(j, switch=True)
    t = time.time()
    while getattr(win.viewer, "_pending", 0) and time.time() - t < 120:
        app.processEvents(); time.sleep(0.05)
    assert len(win.viewer.gl.layers) >= 2
