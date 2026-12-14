"""GarmentFit Studio desktop app (PySide6).

The fit runs in a separate process (multiprocessing, spawn): the window stays responsive, Cancel stops the process, and a
crash in a native library can't close the app.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import asdict, fields

from PySide6 import QtCore, QtGui, QtWidgets

from garmentfit import __version__, license as lic
from garmentfit.pipeline import Options

APP = "GarmentFit Studio"
ACCENT = "#6aa9ff"


def _job(args, q):
    """Child process: run the pipeline, stream log and progress lines back."""
    from garmentfit.pipeline import Options, run
    opt = Options(**args["options"])

    def log(m):
        q.put(("log", m))

    def prog(p, m):
        q.put(("progress", (p, m)))
    try:
        r = run(args["garment"], args["body"], args["out"], opt, face_path=args["face"] or None, name=args["name"], log=log, progress=prog)
        q.put(("done", asdict(r)))
    except Exception as e:  # pragma: no cover
        q.put(("done", {"ok": False, "error": str(e), "gates": [], "renders": {}, "passed": 0, "total": 0}))
    q.put(("exit", None))


def settings():
    return QtCore.QSettings("GarmentFitStudio", "GarmentFitStudio")


class FileRow(QtWidgets.QWidget):
    changed = QtCore.Signal()

    def __init__(self, label, filt, key, hint="", optional=False, is_dir=False):
        super().__init__()
        self.filt, self.key, self.is_dir = filt, key, is_dir
        lay = QtWidgets.QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QtWidgets.QLineEdit(); self.edit.setPlaceholderText(hint)
        self.edit.setText(settings().value(key, "", str))
        self.edit.textChanged.connect(self.changed)
        b = QtWidgets.QPushButton("Browse…"); b.clicked.connect(self.browse)
        lay.addWidget(self.edit, 1); lay.addWidget(b)
        self.setAcceptDrops(True)

    def browse(self):
        if self.is_dir:
            d = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose a folder", self.edit.text())
            if d:
                self.edit.setText(d)
            return
        start = os.path.dirname(self.edit.text()) if self.edit.text() else ""
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose a file", start, self.filt)
        if f:
            self.edit.setText(f)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.edit.setText(e.mimeData().urls()[0].toLocalFile())

    def path(self):
        return self.edit.text().strip().strip('"')

    def remember(self):
        settings().setValue(self.key, self.path())


class ImageView(QtWidgets.QScrollArea):
    def __init__(self):
        super().__init__()
        self.lbl = QtWidgets.QLabel("Check images appear here after a run.")
        self.lbl.setAlignment(QtCore.Qt.AlignCenter)
        self.setWidget(self.lbl); self.setWidgetResizable(True)
        self.pix = None

    def show_image(self, path):
        self.pix = QtGui.QPixmap(path)
        self._fit()

    def resizeEvent(self, e):
        super().resizeEvent(e); self._fit()

    def _fit(self):
        if self.pix and not self.pix.isNull():
            self.lbl.setPixmap(self.pix.scaled(self.viewport().size() * 0.98, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))


class Main(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("%s %s" % (APP, __version__)); self.resize(1360, 860)
        self.proc = None; self.q = None; self.result = None; self.t0 = 0
        central = QtWidgets.QWidget(); self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)

        # ---- left: inputs and options
        left = QtWidgets.QWidget(); left.setFixedWidth(430); L = QtWidgets.QVBoxLayout(left)
        title = QtWidgets.QLabel(APP); title.setStyleSheet("font-size:20px;font-weight:600")
        L.addWidget(title)
        form = QtWidgets.QFormLayout()
        self.garment = FileRow("Garment", "Garment (*.fbx *.glb *.gltf *.obj)", "garment", "Meshy / Tripo download: FBX, GLB or OBJ")
        self.body = FileRow("Body", "Body (*.fbx)", "body", "Character body with skeleton (FBX)")
        self.face = FileRow("Face", "Face (*.fbx)", "face", "Optional: MetaHuman face mesh, for collars")
        form.addRow("Garment", self.garment); form.addRow("Body", self.body); form.addRow("Face (optional)", self.face)
        self.outdir = FileRow("Output", "", "out", "Folder for the results", is_dir=True)
        form.addRow("Output folder", self.outdir)
        L.addLayout(form)

        box = QtWidgets.QGroupBox("Options"); F = QtWidgets.QFormLayout(box)
        self.gtype = QtWidgets.QComboBox(); self.gtype.addItems(["auto", "suit", "top", "dress", "trousers", "coat", "full_character"])
        self.gtype.setToolTip("Auto detects the garment type from its shape (legs, sleeves, shoes, skirt).")
        self.cover = QtWidgets.QComboBox(); self.cover.setEditable(True)
        self.cover.addItems(["auto", "jaw:floor", "jaw:ankle", "neck:floor", "neck:ankle", "jaw:thigh", "neck:hip", "waist:floor", "waist:ankle", "jaw:knee"])
        self.cover.setToolTip("Which part of the body the garment covers, top:bottom. Auto picks it from the garment type.")
        self.tris = QtWidgets.QSpinBox(); self.tris.setRange(20000, 300000); self.tris.setSingleStep(10000); self.tris.setValue(80000)
        self.tris.setToolTip("Triangle budget. AI meshes have 300k-2.5M; 80k keeps detail and runs fast. Below 50k, flat triangles can cut through the body.")
        self.margin = QtWidgets.QDoubleSpinBox(); self.margin.setRange(2, 30); self.margin.setValue(9.0); self.margin.setSuffix(" mm")
        self.margin.setToolTip("Minimum gap between the cloth and the skin.")
        self.slim = QtWidgets.QDoubleSpinBox(); self.slim.setRange(0, 1.2); self.slim.setSingleStep(0.02); self.slim.setValue(0.0); self.slim.setSpecialValueText("auto")
        self.slim.setToolTip("Width of the garment around the body. 0.92 = 8% slimmer. Auto: 0.92 for suits and coats, 1.0 otherwise.")
        self.sleeves = QtWidgets.QCheckBox("Turn sleeves onto the arms"); self.sleeves.setChecked(True)
        self.shoes = QtWidgets.QCheckBox("Keep the garment's shoes"); self.shoes.setChecked(True)
        self.hidebody = QtWidgets.QCheckBox("Hide the body under the clothes (trimmed body FBX + MetaHuman mask)"); self.hidebody.setChecked(True)
        self.hidebody.setToolTip("Removes the skin the garment covers in every test pose, so it can't poke through. Writes <name>_body_hidden.fbx "
                                 "and <name>_body_mask.png (MetaHuman outfit: Body Hidden Face Map Texture).")
        self.collar = QtWidgets.QComboBox(); self.collar.addItems(["auto", "keep", "push"])
        self.collar.setToolTip("Auto: lowers collars taller than 8 cm, then pushes the collar out where the neck would come through. Needs the face file.")
        self.neck = QtWidgets.QDoubleSpinBox(); self.neck.setRange(0, 1); self.neck.setSingleStep(0.05); self.neck.setValue(0.85)
        self.neck.setToolTip("How much the top of the collar follows the neck bone when the head moves.")
        self.texmax = QtWidgets.QComboBox(); self.texmax.addItems(["4096", "2048", "8192"])
        self.flip = QtWidgets.QCheckBox("Normal map: flip green (Meshy → Unreal)"); self.flip.setChecked(True)
        self.specks = QtWidgets.QCheckBox("Clean bright specks on dark cloth"); self.specks.setChecked(True)
        self.retry = QtWidgets.QCheckBox("Try other settings if a quality gate fails"); self.retry.setChecked(True)
        for lab, w in (("Garment type", self.gtype), ("Coverage", self.cover), ("Triangles", self.tris), ("Margin", self.margin), ("Slimness", self.slim),
                       ("", self.sleeves), ("", self.shoes), ("", self.hidebody), ("Collar", self.collar), ("Collar follows neck", self.neck), ("Texture size", self.texmax),
                       ("", self.flip), ("", self.specks), ("", self.retry)):
            F.addRow(lab, w)
        L.addWidget(box)
        self.run_btn = QtWidgets.QPushButton("Fit garment"); self.run_btn.setMinimumHeight(40)
        self.run_btn.setStyleSheet("background:%s;color:#0b0d10;font-weight:600;font-size:15px;border-radius:6px" % ACCENT)
        self.run_btn.clicked.connect(self.start)
        self.cancel_btn = QtWidgets.QPushButton("Cancel"); self.cancel_btn.setEnabled(False); self.cancel_btn.clicked.connect(self.cancel)
        hb = QtWidgets.QHBoxLayout(); hb.addWidget(self.run_btn, 3); hb.addWidget(self.cancel_btn, 1); L.addLayout(hb)
        self.bar = QtWidgets.QProgressBar(); self.bar.setRange(0, 1000); L.addWidget(self.bar)
        self.status = QtWidgets.QLabel(""); self.status.setWordWrap(True); L.addWidget(self.status)
        L.addStretch(1)
        self.lic_lbl = QtWidgets.QLabel(""); L.addWidget(self.lic_lbl)
        lb = QtWidgets.QPushButton("Enter licence key…"); lb.clicked.connect(self.enter_key); L.addWidget(lb)
        root.addWidget(left)

        # ---- right: results
        right = QtWidgets.QTabWidget()
        res = QtWidgets.QWidget(); R = QtWidgets.QVBoxLayout(res)
        self.headline = QtWidgets.QLabel("Load a garment and a body, then press Fit garment."); self.headline.setStyleSheet("font-size:16px;font-weight:600")
        R.addWidget(self.headline)
        self.views = QtWidgets.QComboBox(); self.views.currentTextChanged.connect(self.show_view)
        vb = QtWidgets.QHBoxLayout(); vb.addWidget(QtWidgets.QLabel("Check image:")); vb.addWidget(self.views, 1)
        self.open_btn = QtWidgets.QPushButton("Open output folder"); self.open_btn.clicked.connect(self.open_out); self.open_btn.setEnabled(False)
        self.report_btn = QtWidgets.QPushButton("Open report"); self.report_btn.clicked.connect(self.open_report); self.report_btn.setEnabled(False)
        vb.addWidget(self.open_btn); vb.addWidget(self.report_btn); R.addLayout(vb)
        self.img = ImageView(); R.addWidget(self.img, 3)
        self.table = QtWidgets.QTableWidget(0, 4); self.table.setHorizontalHeaderLabels(["Gate", "Check", "Value", "Result"])
        self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch); self.table.verticalHeader().setVisible(False)
        R.addWidget(self.table, 2)
        right.addTab(res, "Result")
        self.logbox = QtWidgets.QPlainTextEdit(); self.logbox.setReadOnly(True); self.logbox.setFont(QtGui.QFont("Consolas", 9))
        right.addTab(self.logbox, "Log")
        helpw = QtWidgets.QTextBrowser(); helpw.setOpenExternalLinks(True); helpw.setHtml(HELP)
        right.addTab(helpw, "Help")
        root.addWidget(right, 1)

        self.timer = QtCore.QTimer(self); self.timer.timeout.connect(self.poll); self.timer.start(100)
        self.update_licence()
        self.setStyleSheet(STYLE)

    # ----------------------------------------------------------------------------------------------------------------
    def _browse_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder", self.outdir.path())
        if d:
            self.outdir.edit.setText(d)

    def update_licence(self):
        ok, msg, left = lic.status()
        self.lic_lbl.setText(msg); self.licensed = ok; self.trial_left = left

    def enter_key(self):
        key, ok = QtWidgets.QInputDialog.getText(self, "Licence key", "Paste your GarmentFit Studio key:")
        if ok and key:
            good, msg = lic.activate(key)
            QtWidgets.QMessageBox.information(self, APP, msg)
            self.update_licence()

    def options(self) -> Options:
        return Options(garment_type=self.gtype.currentText(), cover=self.cover.currentText().strip() or "auto", triangles=self.tris.value(),
                       margin_mm=self.margin.value(), slim=self.slim.value(), sleeve_fit=self.sleeves.isChecked(),
                       keep_garment_shoes=self.shoes.isChecked(), hide_body=self.hidebody.isChecked(), collar=self.collar.currentText(), neck_follow=self.neck.value(),
                       texture_max=int(self.texmax.currentText()), flip_normal_green=self.flip.isChecked(), speck_clean=self.specks.isChecked(),
                       auto_retry=self.retry.isChecked(), watermark=not self.licensed, export=self.licensed or (self.trial_left or 0) > 0)

    def start(self):
        g, b, f, o = self.garment.path(), self.body.path(), self.face.path(), self.outdir.path()
        problems = []
        if not os.path.isfile(g): problems.append("Choose the garment file.")
        if not os.path.isfile(b): problems.append("Choose the body file (FBX with skeleton).")
        if f and not os.path.isfile(f): problems.append("The face file doesn't exist (leave it empty if you have none).")
        if not o: problems.append("Choose an output folder.")
        if problems:
            QtWidgets.QMessageBox.warning(self, APP, "\n".join(problems)); return
        cover = self.cover.currentText().strip()
        if cover != "auto":
            parts = cover.split(":")
            from garmentfit.pipeline import LANDMARKS
            if len(parts) != 2 or any(p not in LANDMARKS for p in parts):
                QtWidgets.QMessageBox.warning(self, APP, "Coverage must be top:bottom from: " + ", ".join(LANDMARKS)); return
        for w in (self.garment, self.body, self.face, self.outdir):
            w.remember()
        name = os.path.splitext(os.path.basename(g))[0][:60].replace(" ", "_")
        out = os.path.join(o, name)
        args = dict(garment=g, body=b, face=f, out=out, name=name, options=asdict(self.options()))
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue(); self.proc = ctx.Process(target=_job, args=(args, self.q), daemon=False); self.proc.start()   # not daemonic: it starts its own reader processes
        self.t0 = time.time(); self.result = None; self.out = out
        self.logbox.clear(); self.table.setRowCount(0); self.views.clear(); self.bar.setValue(0)
        self.run_btn.setEnabled(False); self.cancel_btn.setEnabled(True); self.headline.setText("Fitting…")

    def closeEvent(self, e):
        if self.proc and self.proc.is_alive():
            self.proc.kill()
        super().closeEvent(e)

    def cancel(self):
        if self.proc and self.proc.is_alive():
            self.proc.kill()
        self.finish({"ok": False, "error": "Cancelled.", "gates": [], "renders": {}, "passed": 0, "total": 0})

    def _handle(self, kind, val):
        if kind == "log":
            self.logbox.appendPlainText(val)
        elif kind == "progress":
            p, m = val; self.bar.setValue(int(p * 1000)); self.status.setText("%s  (%.0f s)" % (m, time.time() - self.t0))
        elif kind == "done":
            self.finish(val)

    def poll(self):
        if not self.q:
            return
        import queue as _queue
        try:
            while self.q is not None:
                self._handle(*self.q.get_nowait())
        except _queue.Empty:
            pass
        if self.q is not None and self.proc is not None and not self.proc.is_alive() and self.result is None:
            # the process has ended: its last messages may still be in the pipe
            try:
                while self.q is not None:
                    self._handle(*self.q.get(timeout=3))
            except _queue.Empty:
                pass
        if self.q is not None and self.proc is not None and not self.proc.is_alive() and self.result is None:
            self.finish({"ok": False, "error": "The fitting process stopped unexpectedly (exit code %s). See the Log tab." % self.proc.exitcode,
                         "gates": [], "renders": {}, "passed": 0, "total": 0})

    def finish(self, r):
        self.result = r; self.q = None
        self.run_btn.setEnabled(True); self.cancel_btn.setEnabled(False)
        if r.get("error"):
            self.headline.setText("Not fitted: " + r["error"]); self.status.setText(""); self.bar.setValue(0)
            return
        if r.get("fbx") and not self.licensed:
            lic.count_export(); self.update_licence()
        n, t = r.get("passed", 0), r.get("total", 0)
        self.headline.setText(("All %d quality gates pass" % t if n == t else "%d of %d quality gates pass" % (n, t)) + "  ·  %.0f s" % r.get("seconds", 0))
        self.headline.setStyleSheet("font-size:16px;font-weight:600;color:%s" % ("#5fd27a" if n == t else "#ffb454"))
        self.table.setRowCount(0)
        for g in r.get("gates", []):
            row = self.table.rowCount(); self.table.insertRow(row)
            for c, v in enumerate((g["id"], g["name"], "%.3g %s" % (g["value"], g["unit"]), "pass" if g["ok"] else "FAIL (limit %s)" % g["limit"])):
                it = QtWidgets.QTableWidgetItem(v)
                if c == 3:
                    it.setForeground(QtGui.QColor("#5fd27a" if g["ok"] else "#ff6b6b"))
                self.table.setItem(row, c, it)
        self.renders = r.get("renders", {})
        self.views.clear(); self.views.addItems(list(self.renders.keys()))
        self.open_btn.setEnabled(True); self.report_btn.setEnabled(bool(r.get("report_html")))
        self.report = r.get("report_html", "")

    def show_view(self, k):
        if k in getattr(self, "renders", {}):
            self.img.show_image(self.renders[k])

    def open_out(self):
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.out))

    def open_report(self):
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.report))


STYLE = """
QWidget{background:#16181c;color:#e6e6e6;font-size:13px}
QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox,QPlainTextEdit,QTableWidget,QTextBrowser{background:#20232a;border:1px solid #333a44;border-radius:4px;padding:3px}
QPushButton{background:#2a2f38;border:1px solid #3a414d;border-radius:5px;padding:6px 10px}
QPushButton:hover{background:#343b46} QPushButton:disabled{color:#666}
QGroupBox{border:1px solid #333a44;border-radius:6px;margin-top:10px;padding-top:8px} QGroupBox::title{left:8px;padding:0 4px}
QTabBar::tab{background:#20232a;padding:7px 14px;border-top-left-radius:5px;border-top-right-radius:5px} QTabBar::tab:selected{background:#2f3540}
QProgressBar{border:1px solid #333a44;border-radius:4px;text-align:center} QProgressBar::chunk{background:#6aa9ff}
QHeaderView::section{background:#20232a;border:none;padding:4px}
"""

HELP = """<h2>GarmentFit Studio</h2>
<p>Fits AI-generated clothing (Meshy, Tripo, …) onto your rigged character and exports it skinned to the character's skeleton.</p>
<h3>Quick start</h3><ol>
<li><b>Garment</b>: the FBX (or GLB/OBJ) from your AI tool. Keep its textures in the same folder.</li>
<li><b>Body</b>: your character's body as FBX with skeleton and skin weights. In Unreal: right-click the body skeletal mesh &gt;
Asset Actions &gt; Export &gt; FBX. MetaHumans and UE5 Mannequin-style skeletons are supported.</li>
<li><b>Face</b> (optional, recommended for shirts and suits): the MetaHuman face mesh exported the same way. A MetaHuman's neck skin is in
the face mesh; with it, collars are fitted to the neck and stay clear of it when the head moves.</li>
<li>Press <b>Fit garment</b>. Check the images and the quality gates, then import the FBX into your engine on the same skeleton.</li></ol>
<h3>Importing into Unreal</h3><p>Import the FBX as a Skeletal Mesh, choose your character's skeleton, and add it to the character
(Leader Pose / Copy Pose from the body). Textures are in the <i>textures</i> folder; the normal map is already converted for Unreal.
If the garment has shoes, also use <i>…_body_feet_hidden.fbx</i> as the body, so the feet don't show through the shoes.</p>
<h3>Quality gates</h3><p>Every fit is measured: no body through the cloth at rest, little in 4 stress poses, no uncovered skin, no torn
or stretched triangles, the neck clear of the collar while nodding/turning/tilting, valid weights, and an exact re-read of the
exported file. Red rows show what to adjust.</p>
<h3>If a gate fails</h3><ul><li>Body through the cloth: raise <b>Margin</b>.</li><li>Uncovered skin: check <b>Coverage</b>; the garment may not reach that far.</li>
<li>Neck: use <b>Collar = auto</b> with the face file, or raise <b>Collar follows neck</b>.</li></ul>"""


def main():
    mp.freeze_support()
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(APP)
    w = Main(); w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
