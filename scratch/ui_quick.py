"""Quick fit like a user: drop a garment, tick two characters, Fit; screenshots while running and when done. usage: ui_quick.py <out> <garment>"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PySide6 import QtCore, QtWidgets


def main():
    out, garment = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    import garmentfit.app.main as M
    st = {}

    def shot(w, n):
        QtWidgets.QApplication.processEvents(); w.grab().save(os.path.join(out, n + ".png"))

    def go():
        w = next(x for x in QtWidgets.QApplication.topLevelWidgets() if isinstance(x, M.Main)); w.resize(1600, 960)
        w.go("quick"); q = w.pages["quick"]; st.update(w=w, q=q)
        for b in q.cbtn.values():
            b.setChecked(False)
        QtCore.QTimer.singleShot(400, lambda: (shot(w, "q0_empty"), q.drop.dropped.emit(garment), QtCore.QTimer.singleShot(300, wait_info)))

    def wait_info():
        q, w = st["q"], st["w"]
        if q.info is None:
            QtCore.QTimer.singleShot(300, wait_info); return
        q.cbtn["Luigj Gurakuqi"].setChecked(True); q.cbtn["Officials (O06)"].setChecked(True)
        QtCore.QTimer.singleShot(300, lambda: (shot(w, "q1_ready"), q.go(), setattr(sys.modules[__name__], "_t", time.time()), QtCore.QTimer.singleShot(4000, mid)))

    def mid():
        shot(st["w"], "q2_running"); wait_done()

    def wait_done():
        q, w = st["q"], st["w"]
        if any(j.state in ("queued", "running") for j in q.jobs) and time.time() - _t < 900:
            QtCore.QTimer.singleShot(500, wait_done); return
        QtCore.QTimer.singleShot(1200, lambda: (shot(w, "q3_done"), open(os.path.join(out, "jobs.txt"), "w").write(
            "\n".join("%s %s %.0fs %s" % (j.title, j.state, j.elapsed(), (j.result or {}).get("summary") or (j.result or {}).get("error")) for j in q.jobs)), w.close(), QtWidgets.QApplication.quit()))
    orig = M.Main.show

    def show(self):
        orig(self); QtCore.QTimer.singleShot(1200, go)
    M.Main.show = show
    M.main([sys.argv[0]])


_t = 0
if __name__ == "__main__":
    main()
