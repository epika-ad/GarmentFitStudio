"""Drive the app like a user: hat job for Isa from the Hat page, then the result, the job list, 3D and the Unreal dialog. Screenshots to <out>."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PySide6 import QtCore, QtWidgets


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    W = r"D:\Ismail\ismaili-game\Tools\Handover_2026-11-10\work"
    import garmentfit.app.main as M
    st = {}

    def shot(w, name):
        w.grab().save(os.path.join(out, name + ".png"))

    def go():
        w = next(x for x in QtWidgets.QApplication.topLevelWidgets() if isinstance(x, M.Main)); w.resize(1600, 960); st["w"] = w
        w.go("hat"); pg = w.pages["hat"]
        pg.char.setCurrentText("Isa Boletini"); pg.apply_character("Isa Boletini")
        pg.preset.setCurrentText("Keep it as on its source head (Isa qeleshe)"); pg.apply_preset()
        pg.form.set_values(dict(hat=W + r"\mh_isa\isa.fbx", source_head=W + r"\mh_isa\isa.fbx", out=os.path.join(out, "jobs"), name="isa_qeleshe"))
        QtCore.QTimer.singleShot(6000, lambda: step1(w, pg))

    def step1(w, pg):
        pg.form.w["hat_mats"].set_checked(["tripo_mat_d5f47c0f"]); pg.form.w["source_head_mats"].set_checked(["Std_Skin_Head"])
        shot(w, "1_hat_form"); st["job"] = pg.submit(); st["t"] = time.time()
        wait(w, pg)

    def wait(w, pg):
        j = st["job"]
        if j.state in ("queued", "running") and time.time() - st["t"] < 300:
            if "mid" not in st and j.state == "running" and j.progress > 0.3:
                st["mid"] = 1; shot(w, "2_running")
            QtCore.QTimer.singleShot(300, lambda: wait(w, pg)); return
        QtCore.QTimer.singleShot(800, lambda: step2(w, pg))

    def step2(w, pg):
        shot(w, "3_hat_result"); pg.result.tabs.setCurrentIndex(1); shot(w, "4_hat_gates")
        w.go("queue"); w.pages["queue"].refresh(); w.pages["queue"].table.selectRow(0); shot(w, "5_jobs")
        w.open_in_3d(st["job"]); st["t"] = time.time(); wait3d(w)

    def wait3d(w):
        if getattr(w.viewer, "_pending", 0) and time.time() - st["t"] < 120:
            QtCore.QTimer.singleShot(300, lambda: wait3d(w)); return
        w.viewer._zoom("head"); w.viewer.gl.view("threequarter")
        QtCore.QTimer.singleShot(1500, lambda: step4(w))

    def step4(w):
        shot(w, "6_viewer_hat")
        d = M.UnrealDialog(w, st["job"]); d.show(); QtWidgets.QApplication.processEvents(); d.copy(); QtWidgets.QApplication.processEvents()
        shot(d, "7_unreal_dialog"); d.close()
        w.go("home"); QtWidgets.QApplication.processEvents(); shot(w, "8_home")
        w.close(); QtWidgets.QApplication.quit()
    orig = M.Main.show

    def show(self):
        orig(self); QtCore.QTimer.singleShot(1200, go)
    M.Main.show = show
    M.main([sys.argv[0]])


if __name__ == "__main__":
    main()
