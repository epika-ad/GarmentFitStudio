import os, sys, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, ".")
if __name__ == "__main__":
    from PySide6 import QtWidgets
    from garmentfit.app.main import Main
    app = QtWidgets.QApplication([])
    w = Main(); w.timer.stop()
    w.garment.edit.setText("testdata/unpacked/G11_1910s_dress_shirt/Meshy_AI_Men_s_1910s_white_cotton_dress_shirt_20261109_texture.fbx")
    w.body.edit.setText("../GarmentFit/work/target_body.fbx"); w.outdir.edit.setText("scratch/uiout")
    w.start()
    for i in range(10):
        time.sleep(0.5); print(i, w.proc.is_alive(), w.proc.exitcode, w.proc.pid, flush=True)
    w.proc.kill()
