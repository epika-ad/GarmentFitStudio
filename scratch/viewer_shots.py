"""Viewer test: load files, then capture front, side, a pose and the clearance heat map. usage: viewer_shots.py <out dir> <files,...>"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PySide6 import QtCore, QtGui, QtWidgets


def main():
    out = sys.argv[1]; files = sys.argv[2].split(","); os.makedirs(out, exist_ok=True)
    fmt = QtGui.QSurfaceFormat(); fmt.setVersion(3, 3); fmt.setProfile(QtGui.QSurfaceFormat.CoreProfile); fmt.setDepthBufferSize(24); fmt.setSamples(4)
    QtGui.QSurfaceFormat.setDefaultFormat(fmt)
    app = QtWidgets.QApplication(sys.argv)
    from garmentfit.app import theme
    app.setStyle("Fusion"); app.setStyleSheet(theme.register_resources())
    from garmentfit.app.viewer import ViewerPanel
    v = ViewerPanel(); v.resize(1400, 900); v.show(); v.add_files(files, clear=True)
    seq = [("front", lambda: v.gl.view("front")), ("side", lambda: v.gl.view("side")), ("threequarter", lambda: v.gl.view("threequarter")),
           ("heat_front", lambda: (v.shade.setCurrentIndex(3), v.gl.view("front"))),
           ("sit", lambda: (v.shade.setCurrentIndex(0), v.pose.setCurrentText("Sit"), v.gl.view("threequarter"))),
           ("sit_heat", lambda: (v.shade.setCurrentIndex(3),)),
           ("arms_fwd", lambda: (v.shade.setCurrentIndex(0), v.pose.setCurrentText("Arms forward"), v.gl.view("side"))),
           ("collar", lambda: (v.pose.setCurrentIndex(0), v.gl.view("threequarter"), v._zoom("collar"))),
           ("feet", lambda: (v.gl.view("front"), v._zoom("feet"))),
           ("wire", lambda: (v.wire.setChecked(True), v._zoom("head")))]
    st = {"i": -1, "n": 0}

    def step():
        if getattr(v, "_pending", 1) > 0:
            return
        st["n"] += 1
        if st["n"] < 6:
            return
        st["n"] = 0
        if st["i"] >= 0:
            v.grab().save(os.path.join(out, "v_%02d_%s.png" % (st["i"], seq[st["i"]][0])))
            if seq[st["i"]][0] in ("heat_front", "sit_heat"):
                open(os.path.join(out, "v_%s.txt" % seq[st["i"]][0]), "w").write(v.clear_lbl.text())
        st["i"] += 1
        if st["i"] >= len(seq):
            app.quit(); return
        seq[st["i"]][1]()
    t = QtCore.QTimer(); t.timeout.connect(step); t.start(200)
    app.exec()


if __name__ == "__main__":
    main()
