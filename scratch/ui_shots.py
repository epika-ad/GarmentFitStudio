"""Open the app, visit every page and save screenshots (for checking the UI). usage: ui_shots.py <out dir> [viewer files,...]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PySide6 import QtCore, QtWidgets  # noqa: E402


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    files = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] else []
    import garmentfit.app.main as M
    app_holder = {}

    def run():
        w = QtWidgets.QApplication.topLevelWidgets()
        w = next(x for x in w if isinstance(x, M.Main))
        w.resize(1600, 960); app_holder["w"] = w
        pages = list(w.pages)
        st = {"i": 0, "wait": 0}

        def step():
            if st["i"] < len(pages):
                k = pages[st["i"]]
                if k == "viewer" and files and st["wait"] == 0:
                    w.viewer.add_files(files, clear=True)
                w.go(k)
                st["wait"] += 1
                need = 40 if (k == "viewer" and files) else 3
                if k == "viewer" and files and getattr(w.viewer, "_pending", 0) > 0:
                    need = 10 ** 6
                if st["wait"] >= need or (k == "viewer" and files and st["wait"] > 3 and getattr(w.viewer, "_pending", 0) == 0 and st.setdefault("vw", st["wait"]) + 8 <= st["wait"]):
                    w.grab().save(os.path.join(out, "page_%02d_%s.png" % (st["i"], k)))
                    if k == "viewer":
                        w.viewer.screenshot(os.path.join(out, "viewer_gl.png"))
                    st["i"] += 1; st["wait"] = 0
            else:
                t.stop(); w.close(); QtWidgets.QApplication.quit()
        t = QtCore.QTimer(); t.timeout.connect(step); t.start(250); app_holder["t"] = t
    orig = M.Main.show

    def show(self):
        orig(self); QtCore.QTimer.singleShot(1500, run)
    M.Main.show = show
    M.main([sys.argv[0]])


if __name__ == "__main__":
    main()
