"""GarmentFit Studio desktop app (PySide6).

Every job runs in its own process (garmentfit.jobs): the window stays responsive, Cancel stops a job, and a crash in a native
library can't close the app. Jobs queue up and run one or more at a time; results stay in the history.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time

from PySide6 import QtCore, QtGui, QtWidgets

from garmentfit import __version__
from garmentfit import license as lic
from garmentfit.app import theme
from garmentfit.app.theme import C, icon
from garmentfit.app.widgets import Describer, FileField, ParamForm, ResultView, settings
from garmentfit.jobs import Job, load_history, save_history
from garmentfit.library import Library, app_root
from garmentfit.ops import OPS
from garmentfit.presets import Presets

APP = "GarmentFit Studio"
NAV = [("home", "Home", "home"), ("quick", "Quick fit", "spark"), ("fit", "Fit AI garment", "shirt"), ("transfer", "CC outfit", "suit"), ("hat", "Hat", "hat"),
       ("shoes", "Rigid shoes", "shoe"), ("mask", "Hidden body", "mask"), ("queue", "Jobs", "queue"), ("viewer", "3D viewer", "cube"),
       ("library", "Characters", "people"), ("settings", "Settings", "gear")]


def default_out_root():
    return os.path.join(app_root(), "output")


# ------------------------------------------------------------------------------------------------------------ jobs
class JobManager(QtCore.QObject):
    changed = QtCore.Signal(object)          # job
    finished = QtCore.Signal(object)
    logged = QtCore.Signal(object, str)

    def __init__(self):
        super().__init__()
        self.jobs = load_history(); self.removed = set()
        self.timer = QtCore.QTimer(self); self.timer.timeout.connect(self.tick); self.timer.start(120)
        self.ext = QtCore.QTimer(self); self.ext.timeout.connect(self.pick_up_external); self.ext.start(3000)
        self._mtime = self._hist_mtime()

    @staticmethod
    def _hist_mtime():
        from garmentfit.jobs import history_path
        try:
            return os.path.getmtime(history_path())
        except OSError:
            return 0

    def pick_up_external(self):
        """Jobs that Claude Code ran through gfit mcp appear in the Jobs list."""
        m = self._hist_mtime()
        if m == self._mtime:
            return
        self._mtime = m
        have = {j.id for j in self.jobs} | self.removed
        new = [j for j in load_history() if j.id not in have]
        for j in new:
            self.jobs.append(j); self.changed.emit(j); self.finished.emit(j)

    def max_parallel(self):
        return max(1, int(settings().value("max_parallel", 1)))

    def submit(self, op_id, params, title):
        j = Job(op_id, params, title); self.jobs.append(j); self.changed.emit(j); self.tick(); return j

    def running(self):
        return [j for j in self.jobs if j.state == "running"]

    def queued(self):
        return [j for j in self.jobs if j.state == "queued"]

    def tick(self):
        for j in self.running():
            for kind, val in j.poll():
                if kind == "log":
                    self.logged.emit(j, val)
                elif kind == "done":
                    self.finished.emit(j); self.save()
            self.changed.emit(j)
        free = self.max_parallel() - len(self.running())
        for j in self.queued()[:max(0, free)]:
            j.start(); self.changed.emit(j)

    def save(self):
        save_history(self.jobs, self.removed); self._mtime = self._hist_mtime()

    def cancel(self, j):
        j.cancel(); self.changed.emit(j); self.save()

    def remove(self, j):
        if j.state in ("queued", "running"):
            j.cancel()
        self.jobs.remove(j); self.removed.add(j.id); self.save(); self.changed.emit(None)

    def shutdown(self):
        for j in self.running():
            j.cancel()
        self.save()


# --------------------------------------------------------------------------------------------------------- tool page
def card(widget=None, margins=16):
    f = QtWidgets.QFrame(); f.setObjectName("Card"); l = QtWidgets.QVBoxLayout(f); l.setContentsMargins(margins, margins, margins, margins); l.setSpacing(10)
    if widget is not None:
        l.addWidget(widget)
    return f


class ToolPage(QtWidgets.QWidget):
    def __init__(self, win, op_id):
        super().__init__(); self.win = win; self.op = OPS[op_id]; self.last_job = None
        root = QtWidgets.QHBoxLayout(self); root.setContentsMargins(24, 20, 24, 20); root.setSpacing(18)
        left = QtWidgets.QVBoxLayout(); left.setSpacing(12)
        hd = QtWidgets.QHBoxLayout()
        ic = QtWidgets.QLabel(); ic.setPixmap(icon(self.op.icon, C["accent"], 30).pixmap(30, 30)); hd.addWidget(ic)
        tt = QtWidgets.QVBoxLayout(); t = QtWidgets.QLabel(self.op.title); t.setObjectName("H1"); s = QtWidgets.QLabel(self.op.subtitle); s.setObjectName("Muted")
        tt.addWidget(t); tt.addWidget(s); hd.addLayout(tt, 1); left.addLayout(hd)
        bar = QtWidgets.QHBoxLayout(); bar.setSpacing(8)
        self.char = QtWidgets.QComboBox(); self.char.setMinimumWidth(190); self.char.setToolTip("Fills the body, face and other files from the Characters library.")
        self.char.activated.connect(lambda *_: self.apply_character())
        self.preset = QtWidgets.QComboBox(); self.preset.setMinimumWidth(200); self.preset.setToolTip("Recipes: settings that worked for a kind of garment.")
        self.preset.activated.connect(lambda *_: self.apply_preset())
        sv = QtWidgets.QPushButton("Save recipe…"); sv.setObjectName("Ghost"); sv.clicked.connect(self.save_preset)
        bar.addWidget(QtWidgets.QLabel("Character")); bar.addWidget(self.char); bar.addSpacing(8); bar.addWidget(QtWidgets.QLabel("Recipe"))
        bar.addWidget(self.preset); bar.addWidget(sv); bar.addStretch(1)
        left.addLayout(bar)
        self.form = ParamForm(self.op)
        sc = QtWidgets.QScrollArea(); sc.setWidgetResizable(True); inner = QtWidgets.QWidget(); il = QtWidgets.QVBoxLayout(inner); il.setContentsMargins(2, 2, 10, 2)
        il.addWidget(self.form); il.addStretch(1); sc.setWidget(inner)
        cf = card(sc, 14); left.addWidget(cf, 1)
        self.problems = QtWidgets.QLabel(""); self.problems.setStyleSheet("color:%s" % C["bad"]); self.problems.setWordWrap(True); left.addWidget(self.problems)
        btns = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("  Run"); self.run_btn.setObjectName("Primary"); self.run_btn.setIcon(icon("play", "#0b0d12")); self.run_btn.clicked.connect(lambda: self.submit())
        self.run_btn.setShortcut("Ctrl+Return"); self.run_btn.setToolTip("Run now (Ctrl+Enter). Jobs queue up if another one is running.")
        self.batch_btn = QtWidgets.QPushButton("Run for several characters…"); self.batch_btn.clicked.connect(self.batch)
        btns.addWidget(self.run_btn, 2); btns.addWidget(self.batch_btn, 1); left.addLayout(btns)
        self.bar = QtWidgets.QProgressBar(); self.bar.setRange(0, 1000); self.bar.setVisible(False); left.addWidget(self.bar)
        self.state = QtWidgets.QLabel(""); self.state.setObjectName("Muted"); left.addWidget(self.state)
        lw = QtWidgets.QWidget(); lw.setLayout(left); lw.setMinimumWidth(500); lw.setMaximumWidth(620)
        root.addWidget(lw, 0)
        self.result = ResultView(); self.result.open3d.connect(win.open_in_3d); self.result.unreal.connect(win.send_to_unreal); self.result.claude.connect(win.ask_claude)
        root.addWidget(card(self.result, 16), 1)
        self.refresh_lists()
        self.form.set_values(json.loads(settings().value("form/" + self.op.id, "{}", str) or "{}"))
        if not self.form.values().get("out"):
            self.form.set_values({"out": settings().value("out_root", default_out_root(), str)})
        self.form.changed.connect(self._remember)

    def refresh_lists(self):
        cur = self.char.currentText()
        self.char.blockSignals(True); self.char.clear(); self.char.addItem("— choose —"); self.char.addItems(self.win.lib.names())
        if cur:
            self.char.setCurrentText(settings().value("char/" + self.op.id, cur, str))
        else:
            self.char.setCurrentText(settings().value("char/" + self.op.id, "— choose —", str))
        self.char.blockSignals(False)
        self.preset.blockSignals(True); self.preset.clear(); self.preset.addItem("— recipe —"); self.preset.addItems(self.win.presets.names(self.op.id)); self.preset.blockSignals(False)

    def _remember(self):
        v = {k: x for k, x in self.form.values().items()}
        settings().setValue("form/" + self.op.id, json.dumps(v)); self.problems.setText("")

    def apply_character(self, name=None):
        name = name or self.char.currentText()
        if not self.win.lib.get(name):
            return
        settings().setValue("char/" + self.op.id, name)
        files = self.win.lib.files(name); roles = self.form.roles(); vals = {}
        for role, key in roles.items():
            if files.get(role):
                vals[key] = files[role]
            elif role in ("face", "hair", "cc"):
                vals[key] = files.get(role, "")
        root = settings().value("out_root", default_out_root(), str)
        cur = self.form.values().get("out", "")
        if not cur or os.path.normcase(os.path.abspath(cur)).startswith(os.path.normcase(os.path.abspath(root))):
            vals["out"] = os.path.join(root, name.replace(" ", "_"))      # results grouped per character under the default folder
        self.form.set_values(vals)
        missing = self.win.lib.check(name)
        self.problems.setText("" if not missing else "Missing files for %s: %s" % (name, ", ".join("%s (%s)" % (r, p) for r, p in missing)))

    def apply_preset(self):
        n = self.preset.currentText()
        if n.startswith("—"):
            return
        self.form.set_values(self.win.presets.get(self.op.id, n))
        self.win.toast("Recipe applied: %s" % n)

    def save_preset(self):
        n, ok = QtWidgets.QInputDialog.getText(self, "Save recipe", "Name of this recipe (shared with everyone using the repo):")
        if ok and n.strip():
            v = {p.key: val for p, val in ((self.op.param(k), x) for k, x in self.form.values().items())
                 if p.kind not in ("file", "files", "dir") and p.key not in ("name",)}
            self.win.presets.save(self.op.id, n.strip(), v); self.refresh_lists(); self.preset.setCurrentText(n.strip())

    def params(self):
        p = self.form.values()
        ch = self.char.currentText()
        if self.win.lib.get(ch):
            p["_character"] = ch
        return p

    def check(self, p):
        probs = self.op.validate(dict(self.op.defaults(), **p))
        self.problems.setText(" ".join(probs)); return not probs

    def submit(self, p=None, quiet=False):
        p = p or self.params()
        if not self.check(p):
            return None
        first = next((p.get(k) for k in ("garment", "cc", "hat", "run") if p.get(k)), None) or (p.get("outfits") or [""])[0]
        nm = p.get("name") or os.path.splitext(os.path.basename(str(first).rstrip("/\\")))[0]
        title = "%s · %s%s" % (self.op.title, nm, (" → " + p["_character"]) if p.get("_character") else "")
        j = self.win.jobs.submit(self.op.id, {k: v for k, v in p.items()}, title)
        self.last_job = j; self.result.show_job(j)
        if not quiet:
            self.win.toast("Started: %s" % title if j.state == "running" else "Queued: %s" % title)
        return j

    def batch(self):
        names = self.win.lib.names()
        if not names:
            QtWidgets.QMessageBox.information(self, APP, "Add characters first (Characters page)."); return
        dlg = QtWidgets.QDialog(self); dlg.setWindowTitle("Run for several characters"); L = QtWidgets.QVBoxLayout(dlg)
        L.addWidget(QtWidgets.QLabel("The same settings, once per character (their body, face and other files):"))
        lst = QtWidgets.QListWidget()
        for n in names:
            it = QtWidgets.QListWidgetItem(n); it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable); it.setCheckState(QtCore.Qt.Unchecked); lst.addItem(it)
        L.addWidget(lst); bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel); L.addWidget(bb)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        chosen = [lst.item(i).text() for i in range(lst.count()) if lst.item(i).checkState() == QtCore.Qt.Checked]
        base = self.form.values(); n = 0
        for ch in chosen:
            p = dict(base); files = self.win.lib.files(ch)
            for role, key in self.form.roles().items():
                if role == "cc" and self.op.id == "transfer":
                    p[key] = files.get("cc") or p.get(key)
                elif files.get(role) or role in ("face", "hair"):
                    p[key] = files.get(role, "")
            p["_character"] = ch; p["out"] = os.path.join(base["out"], ch.replace(" ", "_"))
            if self.submit(p, quiet=True):
                n += 1
        self.win.toast("%d jobs queued" % n)

    def job_changed(self, j):
        if j is not None and j is self.last_job:
            running = j.state == "running"
            self.bar.setVisible(running); self.bar.setValue(int(j.progress * 1000))
            self.state.setText(("%s  ·  %.0f s" % (j.message, j.elapsed())) if running else ("Queued" if j.state == "queued" else ""))
            if j.state not in ("running", "queued"):
                self.result.show_job(j)

    def job_log(self, j, text):
        if j is self.last_job:
            self.result.append_log(text)


# --------------------------------------------------------------------------------------------------------- jobs page
class QueuePage(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__(); self.win = win
        root = QtWidgets.QVBoxLayout(self); root.setContentsMargins(24, 20, 24, 20); root.setSpacing(12)
        t = QtWidgets.QLabel("Jobs"); t.setObjectName("H1"); root.addWidget(t)
        s = QtWidgets.QLabel("Everything that ran or is waiting. Double-click a job to open it in 3D."); s.setObjectName("Muted"); root.addWidget(s)
        bar = QtWidgets.QHBoxLayout()
        self.b_cancel = QtWidgets.QPushButton(" Cancel"); self.b_cancel.setIcon(icon("stop")); self.b_cancel.clicked.connect(self.cancel)
        self.b_rerun = QtWidgets.QPushButton(" Run again"); self.b_rerun.setIcon(icon("refresh")); self.b_rerun.clicked.connect(self.rerun)
        self.b_edit = QtWidgets.QPushButton("Open settings in its tool"); self.b_edit.clicked.connect(self.edit)
        self.b_rm = QtWidgets.QPushButton(" Remove"); self.b_rm.setIcon(icon("trash")); self.b_rm.clicked.connect(self.remove)
        self.b_clear = QtWidgets.QPushButton("Clear finished"); self.b_clear.setObjectName("Ghost"); self.b_clear.clicked.connect(self.clear_done)
        self.filter = QtWidgets.QLineEdit(); self.filter.setPlaceholderText("Filter…"); self.filter.setMaximumWidth(220); self.filter.textChanged.connect(self.refresh)
        for b in (self.b_cancel, self.b_rerun, self.b_edit, self.b_rm, self.b_clear):
            bar.addWidget(b)
        bar.addStretch(1); bar.addWidget(self.filter); root.addLayout(bar)
        sp = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.table = QtWidgets.QTableWidget(0, 6); self.table.setHorizontalHeaderLabels(["", "Job", "Tool", "Progress", "Time", "Result"])
        self.table.verticalHeader().setVisible(False); self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection); self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch); self.table.setColumnWidth(0, 30); self.table.setColumnWidth(3, 150)
        self.table.setShowGrid(False); self.table.itemSelectionChanged.connect(self.select); self.table.cellDoubleClicked.connect(lambda r, c: self.win.open_in_3d(self.current()))
        sp.addWidget(card(self.table, 8))
        self.result = ResultView(); self.result.open3d.connect(win.open_in_3d); self.result.unreal.connect(win.send_to_unreal); self.result.claude.connect(win.ask_claude)
        sp.addWidget(card(self.result, 14)); sp.setSizes([280, 520])
        root.addWidget(sp, 1)
        self.rows = []

    def visible_jobs(self):
        f = self.filter.text().lower()
        return [j for j in reversed(self.win.jobs.jobs) if not f or f in j.title.lower() or f in j.op_id]

    def refresh(self, *_):
        sel = self.current()
        self.rows = self.visible_jobs()
        self.table.setRowCount(len(self.rows))
        for i, j in enumerate(self.rows):
            col = {"done": C["ok"], "failed": C["bad"], "cancelled": C["dim"], "running": C["accent"], "queued": C["muted"]}[j.state]
            ok = (j.result or {}).get("ok")
            mark = {"done": "●" if ok else "◐", "failed": "✖", "cancelled": "–", "running": "◌", "queued": "…"}[j.state]
            it = QtWidgets.QTableWidgetItem(mark); it.setForeground(QtGui.QColor(C["ok"] if j.state == "done" and ok else C["warn"] if j.state == "done" else col))
            it.setTextAlignment(QtCore.Qt.AlignCenter); self.table.setItem(i, 0, it)
            self.table.setItem(i, 1, QtWidgets.QTableWidgetItem(j.title))
            self.table.setItem(i, 2, QtWidgets.QTableWidgetItem(OPS[j.op_id].title if j.op_id in OPS else j.op_id))
            if j.state == "running":
                pb = self.table.cellWidget(i, 3)
                if not isinstance(pb, QtWidgets.QProgressBar):
                    pb = QtWidgets.QProgressBar(); pb.setRange(0, 1000); self.table.setCellWidget(i, 3, pb)
                pb.setValue(int(j.progress * 1000)); pb.setToolTip(j.message)
            else:
                self.table.removeCellWidget(i, 3); self.table.setItem(i, 3, QtWidgets.QTableWidgetItem(j.state.capitalize()))
            self.table.setItem(i, 4, QtWidgets.QTableWidgetItem("%.0f s" % j.elapsed() if j.t0 else ""))
            r = j.result or {}
            self.table.setItem(i, 5, QtWidgets.QTableWidgetItem(r.get("error") or r.get("summary", "") if j.state not in ("running", "queued") else j.message))
        if sel in self.rows:
            self.table.blockSignals(True); self.table.selectRow(self.rows.index(sel)); self.table.blockSignals(False)
        self._buttons()

    def current(self):
        r = self.table.currentRow()
        return self.rows[r] if 0 <= r < len(self.rows) else None

    def select(self):
        self.result.show_job(self.current()); self._buttons()

    def _buttons(self):
        j = self.current()
        self.b_cancel.setEnabled(bool(j and j.state in ("queued", "running")))
        for b in (self.b_rerun, self.b_rm, self.b_edit):
            b.setEnabled(bool(j))

    def job_changed(self, j):
        self.refresh()
        if j is not None and j is self.current() and j.state not in ("running",):
            self.result.show_job(j)

    def job_log(self, j, text):
        if j is self.current():
            self.result.append_log(text)

    def cancel(self):
        j = self.current()
        if j:
            self.win.jobs.cancel(j)

    def rerun(self):
        j = self.current()
        if j:
            self.win.jobs.submit(j.op_id, j.params, j.title)

    def edit(self):
        j = self.current()
        if j and j.op_id in self.win.pages:
            pg = self.win.pages[j.op_id]; pg.form.set_values(j.params)
            if j.params.get("_character"):
                pg.char.setCurrentText(j.params["_character"])
            self.win.go(j.op_id)

    def remove(self):
        j = self.current()
        if j:
            self.win.jobs.remove(j)

    def clear_done(self):
        for j in [j for j in self.win.jobs.jobs if j.state in ("done", "failed", "cancelled")]:
            self.win.jobs.jobs.remove(j); self.win.jobs.removed.add(j.id)
        self.win.jobs.save(); self.refresh(); self.result.show_job(None)


# ------------------------------------------------------------------------------------------------------ library page
class LibraryPage(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__(); self.win = win; self.cur = None
        root = QtWidgets.QVBoxLayout(self); root.setContentsMargins(24, 20, 24, 20); root.setSpacing(12)
        t = QtWidgets.QLabel("Characters"); t.setObjectName("H1"); root.addWidget(t)
        self.where = QtWidgets.QLabel(""); self.where.setObjectName("Muted"); self.where.setWordWrap(True); root.addWidget(self.where)
        h = QtWidgets.QHBoxLayout(); h.setSpacing(16)
        lc = QtWidgets.QVBoxLayout()
        self.list = QtWidgets.QListWidget(); self.list.setMinimumWidth(240); self.list.currentTextChanged.connect(self.show)
        lc.addWidget(self.list, 1)
        r = QtWidgets.QHBoxLayout()
        a = QtWidgets.QPushButton(" New"); a.setIcon(icon("plus")); a.clicked.connect(self.new)
        d = QtWidgets.QPushButton(" Delete"); d.setIcon(icon("trash")); d.clicked.connect(self.delete)
        r.addWidget(a); r.addWidget(d); lc.addLayout(r)
        lw = QtWidgets.QWidget(); lw.setLayout(lc); lw.setMaximumWidth(300); h.addWidget(card(lw, 10))
        ed = QtWidgets.QWidget(); F = QtWidgets.QFormLayout(ed); F.setVerticalSpacing(10); F.setHorizontalSpacing(14)
        self.f = {}
        self.f["name"] = QtWidgets.QLineEdit()
        for k, lab, filt in (("body", "Body FBX", "FBX (*.fbx)"), ("face", "Face FBX", "FBX (*.fbx)"), ("hair", "Hair mesh", "Meshes (*.fbx *.obj *.glb)"),
                             ("cc", "Character Creator FBX", "FBX (*.fbx)")):
            self.f[k] = FileField(filt)
        for k in ("ue_skeleton_mesh", "ue_blueprint", "ue_folder"):
            self.f[k] = QtWidgets.QLineEdit()
        self.f["ue_skeleton_mesh"].setPlaceholderText("/Game/.../SKM_..._BodyMesh  (its skeleton is used for imports)")
        self.f["ue_blueprint"].setPlaceholderText("/Game/.../BP_...  (optional: attach imports to it)")
        self.f["ue_folder"].setPlaceholderText("/Game/.../Outfit  (where imports go)")
        self.f["notes"] = QtWidgets.QPlainTextEdit(); self.f["notes"].setMaximumHeight(90)
        for k, lab in (("name", "Name"), ("body", "Body FBX"), ("face", "Face FBX"), ("hair", "Hair mesh"), ("cc", "Character Creator FBX"),
                       ("ue_skeleton_mesh", "Unreal body mesh"), ("ue_blueprint", "Unreal Blueprint"), ("ue_folder", "Unreal import folder"), ("notes", "Notes")):
            F.addRow(lab, self.f[k])
        rb = QtWidgets.QHBoxLayout()
        sv = QtWidgets.QPushButton("Save"); sv.setObjectName("Primary"); sv.clicked.connect(self.save)
        v3 = QtWidgets.QPushButton(" Open in 3D"); v3.setIcon(icon("cube")); v3.clicked.connect(self.view3d)
        ex = QtWidgets.QPushButton(" Export body from Unreal…"); ex.setIcon(icon("unreal")); ex.clicked.connect(self.export_from_ue)
        rb.addWidget(sv); rb.addWidget(v3); rb.addWidget(ex); rb.addStretch(1); F.addRow("", rb)
        self.status = QtWidgets.QLabel(""); self.status.setObjectName("Muted"); self.status.setWordWrap(True); F.addRow("", self.status)
        edw = QtWidgets.QWidget(); ev = QtWidgets.QVBoxLayout(edw); ev.setContentsMargins(0, 0, 0, 0); ev.addWidget(ed); ev.addStretch(1)
        h.addWidget(card(edw, 18), 1)
        root.addLayout(h, 1)
        self.refresh()

    def refresh(self):
        self.where.setText("Shared library: %s — keep it in the repository so everyone who syncs gets the same characters. Paths inside the repo are stored relative." % self.win.lib.path)
        cur = self.list.currentItem().text() if self.list.currentItem() else None
        self.list.blockSignals(True); self.list.clear()
        for n in self.win.lib.names():
            miss = self.win.lib.check(n)
            it = QtWidgets.QListWidgetItem(icon("people", C["bad"] if miss else C["ok"]), n); it.setToolTip("Missing: %s" % miss if miss else "All files found")
            self.list.addItem(it)
        self.list.blockSignals(False)
        if cur and cur in self.win.lib.names():
            self.list.setCurrentRow(self.win.lib.names().index(cur))
        elif self.list.count():
            self.list.setCurrentRow(0)

    def show(self, name):
        c = self.win.lib.get(name); self.cur = name if c else None
        if not c:
            return
        self.f["name"].setText(c["name"])
        for k in ("body", "face", "hair", "cc"):
            self.f[k].set(self.win.lib.resolve(c.get(k, "")))
        for k in ("ue_skeleton_mesh", "ue_blueprint", "ue_folder"):
            self.f[k].setText(c.get(k, ""))
        self.f["notes"].setPlainText(c.get("notes", ""))
        miss = self.win.lib.check(name)
        self.status.setText("All files found." if not miss else "Missing: " + ", ".join("%s (%s)" % m for m in miss))

    def entry(self):
        e = {"name": self.f["name"].text().strip(), "notes": self.f["notes"].toPlainText().strip()}
        for k in ("body", "face", "hair", "cc"):
            e[k] = self.f[k].path()
        for k in ("ue_skeleton_mesh", "ue_blueprint", "ue_folder"):
            e[k] = self.f[k].text().strip()
        return e

    def save(self):
        e = self.entry()
        if not e["name"]:
            QtWidgets.QMessageBox.warning(self, APP, "Give the character a name."); return
        self.win.lib.upsert(e, old_name=self.cur); self.cur = e["name"]; self.refresh(); self.win.library_changed(); self.win.toast("Saved %s" % e["name"])

    def new(self):
        self.list.clearSelection(); self.cur = None
        for k, w in self.f.items():
            w.set("") if isinstance(w, FileField) else (w.setPlainText("") if isinstance(w, QtWidgets.QPlainTextEdit) else w.setText(""))
        self.f["name"].setFocus()

    def delete(self):
        if self.cur and QtWidgets.QMessageBox.question(self, APP, "Remove %s from the library? (No files are deleted.)" % self.cur) == QtWidgets.QMessageBox.Yes:
            self.win.lib.remove(self.cur); self.cur = None; self.refresh(); self.win.library_changed()

    def view3d(self):
        e = self.entry(); items = [dict(path=e["body"], role="body")] + ([dict(path=e["face"], role="face")] if e["face"] else [])
        items = [i for i in items if i["path"] and os.path.isfile(i["path"])]
        if items:
            self.win.viewer.add_files(items, clear=True); self.win.go("viewer")

    def export_from_ue(self):
        e = self.entry()
        if not e["ue_skeleton_mesh"]:
            QtWidgets.QMessageBox.information(self, APP, "Set the Unreal body mesh path first."); return
        from garmentfit import unreal_bridge as ub
        d = os.path.join(app_root(), "characters_src", (e["name"] or "character").replace(" ", "_")); os.makedirs(d, exist_ok=True)
        body = os.path.join(d, "body.fbx").replace("\\", "/"); face = os.path.join(d, "face.fbx").replace("\\", "/")
        face_asset = e["ue_skeleton_mesh"].replace("/Body/", "/Face/").replace("_BodyMesh", "_FaceMesh")
        script = os.path.join(d, "ue_export.py")
        open(script, "w", encoding="utf-8").write(EXPORT_SCRIPT % dict(jobs=json.dumps([[e["ue_skeleton_mesh"], body], [face_asset, face]]), log=os.path.join(d, "ue_export.log").replace("\\", "/")))
        ok, msg = ub.run_in_editor(script)
        if not ok:
            QtWidgets.QApplication.clipboard().setText(ub.console_command(script))
            msg += "\n\nThe command is on the clipboard: paste it in Unreal's Output Log (Cmd) and press Enter."
        else:
            self.f["body"].set(body)
            if os.path.isfile(face):
                self.f["face"].set(face)
        QtWidgets.QMessageBox.information(self, APP, "Body: %s\nFace (guessed): %s\n\n%s\n\nAfter the export, set the Body / Face fields to these files and Save." % (body, face, msg))


EXPORT_SCRIPT = r'''# GarmentFit Studio: export a character's body and face meshes (LOD0, no morphs) for fitting.
import json, unreal
log = []
for a, f in json.loads(r"""%(jobs)s"""):
    if not unreal.EditorAssetLibrary.does_asset_exist(a):
        log.append("missing " + a); continue
    t = unreal.AssetExportTask(); t.object = unreal.load_asset(a); t.filename = f; t.automated = True; t.prompt = False; t.replace_identical = True
    o = unreal.FbxExportOption(); o.set_editor_property("level_of_detail", False); o.set_editor_property("export_morph_targets", False); t.options = o
    log.append("%%s -> %%s %%s" %% (a, f, unreal.Exporter.run_asset_export_task(t)))
open(r"%(log)s", "w").write("\n".join(log))
'''


# ------------------------------------------------------------------------------------------------------ settings page
class SettingsPage(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__(); self.win = win
        root = QtWidgets.QVBoxLayout(self); root.setContentsMargins(24, 20, 24, 20); root.setSpacing(12)
        t = QtWidgets.QLabel("Settings"); t.setObjectName("H1"); root.addWidget(t)
        w = QtWidgets.QWidget(); F = QtWidgets.QFormLayout(w); F.setVerticalSpacing(12); F.setHorizontalSpacing(16)
        self.out = FileField(is_dir=True); self.out.set(settings().value("out_root", default_out_root(), str))
        self.par = QtWidgets.QSpinBox(); self.par.setRange(1, 4); self.par.setValue(int(settings().value("max_parallel", 1)))
        self.par.setToolTip("Jobs at the same time. Each fit can use several GB of memory; 1 is safest on 16 GB.")
        self.libp = FileField("JSON (*.json)"); self.libp.set(self.win.lib.path)
        self.proj = FileField("Unreal project (*.uproject)"); self.edexe = FileField("UnrealEditor.exe (UnrealEditor.exe)")
        from garmentfit import unreal_bridge as ub
        proj = settings().value("ue_project", "", str) or ub.find_project(app_root())
        self.proj.set(proj); self.edexe.set(settings().value("ue_editor", "", str) or ub.find_editor_exe(proj))
        self.open3d = QtWidgets.QCheckBox("Open results in the 3D viewer when a job finishes"); self.open3d.setChecked(settings().value("open3d", False, bool))
        self.notify = QtWidgets.QCheckBox("Windows notification when a job finishes"); self.notify.setChecked(settings().value("notify", True, bool))
        F.addRow("Default output folder", self.out); F.addRow("Jobs at the same time", self.par); F.addRow("Character library", self.libp)
        F.addRow("Unreal project", self.proj); F.addRow("Unreal editor", self.edexe); F.addRow("", self.open3d); F.addRow("", self.notify)
        sv = QtWidgets.QPushButton("Save settings"); sv.setObjectName("Primary"); sv.clicked.connect(self.save); F.addRow("", sv)
        root.addWidget(card(w, 18))
        lw = QtWidgets.QWidget(); LF = QtWidgets.QHBoxLayout(lw)
        self.lic = QtWidgets.QLabel(""); LF.addWidget(self.lic, 1)
        root.addWidget(card(lw, 14))
        about = QtWidgets.QLabel("%s %s · Python %s · fits run offline on this computer. Command line: gfit.exe --help (next to the app)." % (
            APP, __version__, sys.version.split()[0]))
        about.setObjectName("Muted"); root.addWidget(about); root.addStretch(1)
        self.update_lic()

    def update_lic(self):
        ok, msg, left = lic.status(); self.lic.setText(("✔ " if ok else "") + msg)

    def key(self):
        k, ok = QtWidgets.QInputDialog.getText(self, "Licence key", "Paste your GarmentFit Studio key:")
        if ok and k:
            good, msg = lic.activate(k); QtWidgets.QMessageBox.information(self, APP, msg); self.update_lic()

    def save(self):
        s = settings(); s.setValue("out_root", self.out.path()); s.setValue("max_parallel", self.par.value()); s.setValue("ue_project", self.proj.path())
        s.setValue("ue_editor", self.edexe.path()); s.setValue("open3d", self.open3d.isChecked()); s.setValue("notify", self.notify.isChecked())
        if self.libp.path() and os.path.normcase(self.libp.path()) != os.path.normcase(self.win.lib.path):
            s.setValue("library", self.libp.path()); self.win.lib = Library(self.libp.path()); self.win.presets = Presets(self.win.lib); self.win.library_changed()
        self.win.toast("Settings saved")


# ---------------------------------------------------------------------------------------------------------- home page
class HomePage(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__(); self.win = win
        root = QtWidgets.QVBoxLayout(self); root.setContentsMargins(32, 28, 32, 24); root.setSpacing(16)
        hero = QtWidgets.QHBoxLayout()
        lg = QtWidgets.QLabel(); lg.setPixmap(theme.logo_pixmap(64)); hero.addWidget(lg)
        tv = QtWidgets.QVBoxLayout(); t = QtWidgets.QLabel(APP); t.setObjectName("H1")
        s = QtWidgets.QLabel("Fit any clothes onto your characters: AI garments, Character Creator outfits, hats and shoes. Check them in 3D, send them to Unreal.")
        s.setObjectName("Muted"); s.setWordWrap(True); tv.addWidget(t); tv.addWidget(s); hero.addLayout(tv, 1); root.addLayout(hero)
        grid = QtWidgets.QGridLayout(); grid.setSpacing(14)
        tiles = [("fit", "Fit AI garment", "Meshy, Tripo… any pose, no body needed. Quality gates, hidden body, textures for Unreal.", "shirt"),
                 ("transfer", "Character Creator outfit", "Tailored CC clothes onto a MetaHuman, exactly like the original.", "suit"),
                 ("hat", "Hat", "Qeleshe, fez, caps: uniform scale on the hat line, clear of hair.", "hat"),
                 ("shoes", "Rigid shoes", "Stiff, foot-fitted shoes; the hem goes into the shoe.", "shoe"),
                 ("mask", "Hidden body", "One body mask for every piece a character wears.", "mask"),
                 ("viewer", "3D viewer", "Orbit, test poses, clearance heat map, screenshots.", "cube")]
        for i, (key, title, sub, ic) in enumerate(tiles):
            grid.addWidget(self._tile(key, title, sub, ic), i // 3, i % 3)
        root.addLayout(grid)
        low = QtWidgets.QHBoxLayout(); low.setSpacing(14)
        self.recent = QtWidgets.QListWidget(); self.recent.itemDoubleClicked.connect(self._open_recent)
        rc = card(None, 14); rl = rc.layout(); h = QtWidgets.QLabel("Recent jobs"); h.setObjectName("H2"); rl.addWidget(h); rl.addWidget(self.recent)
        self.chars = QtWidgets.QListWidget(); self.chars.itemDoubleClicked.connect(lambda it: (self.win.go("library"), self.win.pages["library"].list.setCurrentRow(self.chars.row(it))))
        cc = card(None, 14); cl = cc.layout(); h2 = QtWidgets.QLabel("Characters"); h2.setObjectName("H2"); cl.addWidget(h2); cl.addWidget(self.chars)
        low.addWidget(rc, 3); low.addWidget(cc, 2); root.addLayout(low, 1)
        self.refresh()

    def _tile(self, key, title, sub, ic):
        f = QtWidgets.QFrame(); f.setObjectName("Tile"); f.setCursor(QtCore.Qt.PointingHandCursor); f.setMinimumHeight(118)
        l = QtWidgets.QVBoxLayout(f); l.setContentsMargins(18, 16, 18, 16)
        top = QtWidgets.QHBoxLayout(); a = QtWidgets.QLabel(); a.setPixmap(icon(ic, C["accent"], 26).pixmap(26, 26)); top.addWidget(a); top.addStretch(1); l.addLayout(top)
        t = QtWidgets.QLabel(title); t.setObjectName("H2"); s = QtWidgets.QLabel(sub); s.setObjectName("Muted"); s.setWordWrap(True)
        l.addWidget(t); l.addWidget(s); l.addStretch(1)
        f.mousePressEvent = lambda e, k=key: self.win.go(k)
        return f

    def refresh(self):
        self.recent.clear(); self._jobs = list(reversed(self.win.jobs.jobs))[:30]
        for j in self._jobs:
            r = j.result or {}
            mark = "●" if j.state == "done" and r.get("ok") else "◐" if j.state == "done" else "✖" if j.state == "failed" else "◌"
            it = QtWidgets.QListWidgetItem("%s  %s   —  %s" % (mark, j.title, r.get("error") or r.get("summary") or j.state)); self.recent.addItem(it)
        self.chars.clear()
        for n in self.win.lib.names():
            self.chars.addItem(QtWidgets.QListWidgetItem(icon("people", C["bad"] if self.win.lib.check(n) else C["ok"]), n))

    def _open_recent(self, it):
        j = self._jobs[self.recent.row(it)]; self.win.go("queue"); q = self.win.pages["queue"]; q.refresh()
        if j in q.rows:
            q.table.selectRow(q.rows.index(j))


# ------------------------------------------------------------------------------------------------------ Unreal dialog
class UnrealDialog(QtWidgets.QDialog):
    def __init__(self, win, job):
        super().__init__(win); self.win = win; self.job = job
        self.setWindowTitle("Send to Unreal"); self.setMinimumWidth(620)
        L = QtWidgets.QVBoxLayout(self); L.setSpacing(10)
        r = job.result or {}
        F = QtWidgets.QFormLayout(); F.setVerticalSpacing(10)
        self.char = QtWidgets.QComboBox(); self.char.addItems(win.lib.names()); self.char.setCurrentText(job.params.get("_character", ""))
        nm = job.params.get("name") or os.path.basename((r.get("out_dir") or "Garment").rstrip("/\\"))
        self.name = QtWidgets.QLineEdit(nm.replace(" ", "_"))
        self.folder = QtWidgets.QLineEdit(); self.attach = QtWidgets.QCheckBox("Attach to the character's Blueprint (Body = hidden body, plus Outfit / Hat / Shoes components)")
        self.char.currentTextChanged.connect(self._char); self._char(self.char.currentText())
        F.addRow("Character", self.char); F.addRow("Asset name", self.name); F.addRow("Unreal folder", self.folder); F.addRow("", self.attach)
        L.addLayout(F)
        self.items = QtWidgets.QLabel("Imports: " + ", ".join("%s (%s)" % (os.path.basename(v["path"]), v["role"]) for v in r.get("view", []) if v.get("role") != "face"))
        self.items.setObjectName("Muted"); self.items.setWordWrap(True); L.addWidget(self.items)
        self.out = QtWidgets.QPlainTextEdit(); self.out.setReadOnly(True); self.out.setMaximumHeight(140); L.addWidget(self.out)
        bb = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton(" Send to the running editor"); b1.setObjectName("Primary"); b1.setIcon(icon("unreal", "#0b0d12")); b1.clicked.connect(self.send)
        b2 = QtWidgets.QPushButton("Copy command"); b2.clicked.connect(self.copy)
        b3 = QtWidgets.QPushButton("Open Unreal and import"); b3.clicked.connect(self.launch)
        bc = QtWidgets.QPushButton("Close"); bc.clicked.connect(self.accept)
        for b in (b1, b2, b3):
            bb.addWidget(b)
        bb.addStretch(1); bb.addWidget(bc); L.addLayout(bb)
        tip = QtWidgets.QLabel("Send needs Edit > Project Settings > Plugins > Python > Enable Remote Execution in the editor. "
                               "Copy puts py \"…/ue_import.py\" on the clipboard for the Output Log (Cmd).")
        tip.setObjectName("Muted"); tip.setWordWrap(True); L.addWidget(tip)

    def _char(self, n):
        c = self.win.lib.get(n) or {}
        self.folder.setText(c.get("ue_folder") or "/Game/GarmentFit/%s" % self.name.text())
        self.attach.setEnabled(bool(c.get("ue_blueprint")))

    def script(self):
        from garmentfit import unreal_bridge as ub
        c = dict(self.win.lib.get(self.char.currentText()) or {}); c["ue_folder"] = self.folder.text().strip()
        path, job = ub.write_import_script(self.job.result, c, self.name.text().strip() or "Garment", attach=self.attach.isChecked() and self.attach.isEnabled())
        self.out.appendPlainText("Import script: %s" % path)
        return path

    def send(self):
        from garmentfit import unreal_bridge as ub
        try:
            p = self.script()
        except Exception as e:  # noqa: BLE001
            self.out.appendPlainText(str(e)); return
        self.out.appendPlainText("Looking for a running editor…"); QtWidgets.QApplication.processEvents()
        ok, msg = ub.run_in_editor(p)
        log = os.path.join(os.path.dirname(p), "ue_import.log")
        if ok and os.path.isfile(log):
            msg = open(log, encoding="utf-8", errors="replace").read()
        self.out.appendPlainText(("Done.\n" if ok else "") + msg)

    def copy(self):
        from garmentfit import unreal_bridge as ub
        try:
            p = self.script()
        except Exception as e:  # noqa: BLE001
            self.out.appendPlainText(str(e)); return
        QtWidgets.QApplication.clipboard().setText(ub.console_command(p))
        self.out.appendPlainText("On the clipboard: %s\nIn Unreal: Window > Output Log, choose Cmd, paste, Enter." % ub.console_command(p))

    def launch(self):
        from garmentfit import unreal_bridge as ub
        try:
            p = self.script()
            if ub.editor_running():
                self.out.appendPlainText("An editor is already running: use Send or Copy command."); return
            ub.open_editor_with(p, settings().value("ue_project", "", str) or ub.find_project(app_root()),
                                settings().value("ue_editor", "", str) or ub.find_editor_exe(ub.find_project(app_root())))
            self.out.appendPlainText("Unreal is starting; it imports when the project has loaded.")
        except Exception as e:  # noqa: BLE001
            self.out.appendPlainText(str(e))


# ------------------------------------------------------------------------------------------------------- main window
class Main(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("%s %s" % (APP, __version__)); self.setWindowIcon(theme.app_icon())
        self.lib = Library(settings().value("library", "", str) or None); self.presets = Presets(self.lib)
        self.jobs = JobManager()
        root = QtWidgets.QWidget(); root.setObjectName("Root"); self.setCentralWidget(root)
        H = QtWidgets.QHBoxLayout(root); H.setContentsMargins(0, 0, 0, 0); H.setSpacing(0)
        nav = QtWidgets.QFrame(); nav.setObjectName("Nav"); nav.setFixedWidth(214)
        N = QtWidgets.QVBoxLayout(nav); N.setContentsMargins(12, 16, 12, 12); N.setSpacing(3)
        brand = QtWidgets.QHBoxLayout(); lg = QtWidgets.QLabel(); lg.setPixmap(theme.logo_pixmap(34)); brand.addWidget(lg)
        bt = QtWidgets.QVBoxLayout(); bt.setSpacing(0); a = QtWidgets.QLabel("GarmentFit"); a.setObjectName("AppName"); b = QtWidgets.QLabel("Studio %s" % __version__); b.setObjectName("AppSub")
        bt.addWidget(a); bt.addWidget(b); brand.addLayout(bt, 1); N.addLayout(brand); N.addSpacing(16)
        self.stack = QtWidgets.QStackedWidget(); self.pages = {}; self.navb = {}
        grp = QtWidgets.QButtonGroup(self); grp.setExclusive(True)
        from garmentfit.app.viewer import ViewerPanel
        self.viewer = ViewerPanel()
        for key, label, ic in NAV:
            if key in OPS:
                pg = ToolPage(self, key)
            elif key == "quick":
                from garmentfit.app.quick_page import QuickPage
                pg = QuickPage(self)
            elif key == "home":
                pg = None
            elif key == "queue":
                pg = QueuePage(self)
            elif key == "viewer":
                pg = self.viewer
            elif key == "library":
                pg = LibraryPage(self)
            else:
                pg = SettingsPage(self)
            if key == "home":
                continue
            self.pages[key] = pg; self.stack.addWidget(pg)
        self.pages["home"] = HomePage(self); self.stack.insertWidget(0, self.pages["home"])
        for i, (key, label, ic) in enumerate(NAV):
            if key in ("queue", "library"):
                N.addSpacing(10)
            btn = QtWidgets.QPushButton("  " + label); btn.setObjectName("NavBtn"); btn.setIcon(icon(ic)); btn.setIconSize(QtCore.QSize(19, 19))
            btn.setCheckable(True); btn.clicked.connect(lambda _=False, k=key: self.go(k)); grp.addButton(btn); N.addWidget(btn); self.navb[key] = btn
        N.addStretch(1)
        cc = QtWidgets.QPushButton("  Claude Code"); cc.setObjectName("NavBtn"); cc.setIcon(icon("spark", C["accent"])); cc.setIconSize(QtCore.QSize(19, 19))
        cc.setToolTip("Open Claude Code in this project. It can run every GarmentFit tool and look at the results (garmentfit MCP server).")
        cc.clicked.connect(lambda: self.ask_claude(None)); N.addWidget(cc)
        self.mini = QtWidgets.QLabel(""); self.mini.setObjectName("Muted"); self.mini.setWordWrap(True); N.addWidget(self.mini)
        self.mini_bar = QtWidgets.QProgressBar(); self.mini_bar.setRange(0, 1000); self.mini_bar.setVisible(False); N.addWidget(self.mini_bar)
        H.addWidget(nav); H.addWidget(self.stack, 1)
        self.status = QtWidgets.QStatusBar(); self.setStatusBar(self.status)
        self.toast_lbl = QtWidgets.QLabel("", self); self.toast_lbl.setObjectName("Toast"); self.toast_lbl.hide()
        self.toast_timer = QtCore.QTimer(self); self.toast_timer.setSingleShot(True); self.toast_timer.timeout.connect(self.toast_lbl.hide)
        self.jobs.changed.connect(self._job_changed); self.jobs.logged.connect(self._job_log); self.jobs.finished.connect(self._job_finished)
        self.tray = QtWidgets.QSystemTrayIcon(theme.app_icon(), self); self.tray.setToolTip(APP)
        if QtWidgets.QSystemTrayIcon.isSystemTrayAvailable():
            self.tray.show()
        self.restoreGeometry(settings().value("geometry", QtCore.QByteArray()))
        if not settings().value("geometry"):
            self.resize(1500, 920)
        self.go(settings().value("page", "quick", str) if settings().value("page", "quick", str) in self.pages else "quick")
        self._licence_file()
        for k, sc in (("Ctrl+1", "fit"), ("Ctrl+2", "transfer"), ("Ctrl+3", "hat"), ("Ctrl+4", "shoes"), ("Ctrl+5", "mask"), ("Ctrl+J", "queue"), ("Ctrl+D", "viewer")):
            QtGui.QShortcut(QtGui.QKeySequence(k), self, activated=lambda s=sc: self.go(s))

    def _licence_file(self):
        """A licence.key file next to the app (team build) activates it on first start."""
        ok, _, _ = lic.status()
        if ok:
            return
        for d in (app_root(), os.path.dirname(sys.executable)):
            f = os.path.join(d, "licence.key")
            if os.path.isfile(f):
                good, msg = lic.activate(open(f, encoding="utf-8").read().strip())
                if good:
                    self.pages["settings"].update_lic(); return

    def go(self, key):
        self.stack.setCurrentWidget(self.pages[key]); self.navb[key].setChecked(True); settings().setValue("page", key)
        if key == "home":
            self.pages["home"].refresh()
        elif key == "queue":
            self.pages["queue"].refresh()

    def toast(self, text, ms=2600):
        self.toast_lbl.setText(text); self.toast_lbl.adjustSize()
        self.toast_lbl.move(self.width() - self.toast_lbl.width() - 24, self.height() - self.toast_lbl.height() - 44)
        self.toast_lbl.show(); self.toast_lbl.raise_(); self.toast_timer.start(ms)

    def library_changed(self):
        for k in OPS:
            self.pages[k].refresh_lists()
        self.pages["quick"].refresh_chars()
        self.pages["home"].refresh(); self.pages["library"].refresh()

    def _job_changed(self, j):
        for k in list(OPS) + ["quick"]:
            self.pages[k].job_changed(j)
        if self.stack.currentWidget() is self.pages["queue"]:
            self.pages["queue"].job_changed(j)
        run = self.jobs.running(); q = self.jobs.queued()
        if run:
            r = run[0]; self.mini.setText("%s\n%s" % (r.title, r.message)); self.mini_bar.setVisible(True); self.mini_bar.setValue(int(r.progress * 1000))
            self.status.showMessage("%d running, %d queued" % (len(run), len(q)))
        else:
            self.mini.setText("%d queued" % len(q) if q else ""); self.mini_bar.setVisible(False)
            self.status.showMessage("Ready" if not q else "%d queued" % len(q))

    def _job_log(self, j, text):
        for k in list(OPS) + ["quick"]:
            self.pages[k].job_log(j, text)
        self.pages["queue"].job_log(j, text)

    def _job_finished(self, j):
        r = j.result or {}
        msg = r.get("error") or r.get("summary", "")
        self.toast(("✔ " if r.get("ok") else "") + "%s — %s" % (j.title, msg), 5000)
        if settings().value("notify", True, bool) and self.tray.isVisible() and not self.isActiveWindow():
            self.tray.showMessage(j.title, msg, QtWidgets.QSystemTrayIcon.Information if r.get("ok") else QtWidgets.QSystemTrayIcon.Warning, 6000)
        if settings().value("open3d", False, bool) and not r.get("error"):
            self.open_in_3d(j, switch=False)
        QtWidgets.QApplication.alert(self)

    def open_in_3d(self, job, switch=True):
        if not job or not job.result:
            return
        items = [v for v in job.result.get("view", []) if v.get("path") and os.path.isfile(v["path"])]
        if not items:
            self.toast("Nothing to show in 3D for this job"); return
        self.viewer.add_files(items, clear=True)
        if switch:
            self.go("viewer")

    def ask_claude(self, job=None):
        """Open Claude Code in a terminal at the repository, with this job's result as the first message."""
        import shutil
        import subprocess
        from garmentfit.claude_link import claude_prompt, ensure_mcp_config
        from garmentfit.library import repo_root
        root = repo_root(app_root()) or app_root()
        claude = shutil.which("claude") or shutil.which("claude.cmd")
        if not claude:
            QtWidgets.QMessageBox.information(self, APP, "Claude Code isn't installed on this computer.\n\nInstall it with:\n"
                                              "npm install -g @anthropic-ai/claude-code\n\nthen press this button again.")
            return
        note = ensure_mcp_config(root)
        prompt = claude_prompt(job) if job is not None else ""
        cmd = ["cmd", "/k", "claude"] + ([prompt] if prompt else [])
        wt = shutil.which("wt")
        try:
            if wt:
                subprocess.Popen([wt, "-d", root] + cmd, cwd=root)
            else:
                subprocess.Popen(cmd, cwd=root, creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
            self.toast("Claude Code is opening in a terminal" + (" · " + note if note else ""), 4500)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, APP, "Couldn't start Claude Code: %s" % e)

    def send_to_unreal(self, job):
        if job and job.result:
            UnrealDialog(self, job).exec()

    def closeEvent(self, e):
        if self.jobs.running() and QtWidgets.QMessageBox.question(self, APP, "Jobs are still running. Stop them and quit?") != QtWidgets.QMessageBox.Yes:
            e.ignore(); return
        settings().setValue("geometry", self.saveGeometry()); self.jobs.shutdown(); self.tray.hide()
        super().closeEvent(e)


def selftest(w, out):
    """GarmentFitStudio.exe --selftest <folder>: screenshots of every page and of a character in 3D, plus selftest.txt; then quit."""
    os.makedirs(out, exist_ok=True)
    lines = ["%s %s, Python %s, frozen %s" % (APP, __version__, sys.version.split()[0], getattr(sys, "frozen", False)), "library %s (%d characters)" % (w.lib.path, len(w.lib.names()))]
    pages = [k for k, _, _ in NAV]; st = {"i": 0, "n": 0}
    first = next((n for n in w.lib.names() if not w.lib.check(n)), None)

    def step():
        if st["i"] < len(pages):
            k = pages[st["i"]]
            if st["n"] == 0:
                if k == "viewer" and first:
                    f = w.lib.files(first); w.viewer.add_files([dict(path=f["body"], role="body")] + ([dict(path=f["face"], role="face")] if f["face"] else []), clear=True)
                w.go(k)
            st["n"] += 1
            if k == "viewer" and first and (getattr(w.viewer, "_pending", 0) or st["n"] < 8) and st["n"] < 600:
                return
            if st["n"] < 3:
                return
            w.grab().save(os.path.join(out, "%02d_%s.png" % (st["i"], k))); lines.append("page %s ok" % k)
            if k == "viewer":
                lines.append("3D layers loaded: %d (%s)" % (len(w.viewer.gl.layers), first))
                try:
                    lines.append("OpenGL: %s" % w.viewer.gl.ctx.info.get("GL_RENDERER"))
                except Exception as e:  # noqa: BLE001
                    lines.append("OpenGL info: %s" % e)
            st["i"] += 1; st["n"] = 0
        else:
            t.stop(); open(os.path.join(out, "selftest.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\nok\n")
            w.close(); QtWidgets.QApplication.quit()
    t = QtCore.QTimer(w); t.timeout.connect(step); t.start(200)


def main(argv=None):
    mp.freeze_support()
    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    fmt = QtGui.QSurfaceFormat(); fmt.setVersion(3, 3); fmt.setProfile(QtGui.QSurfaceFormat.CoreProfile); fmt.setDepthBufferSize(24); fmt.setSamples(4)
    QtGui.QSurfaceFormat.setDefaultFormat(fmt)
    app = QtWidgets.QApplication(sys.argv if argv is None else argv)
    app.setApplicationName(APP); app.setOrganizationName("GarmentFitStudio"); app.setWindowIcon(theme.app_icon()); app.setStyle("Fusion")
    pal = app.palette()
    for role, col in ((QtGui.QPalette.Window, C["bg"]), (QtGui.QPalette.Base, C["panel"]), (QtGui.QPalette.Text, C["text"]), (QtGui.QPalette.WindowText, C["text"]),
                      (QtGui.QPalette.Button, C["card2"]), (QtGui.QPalette.ButtonText, C["text"]), (QtGui.QPalette.Highlight, C["sel"]), (QtGui.QPalette.HighlightedText, C["text"]),
                      (QtGui.QPalette.ToolTipBase, C["card2"]), (QtGui.QPalette.ToolTipText, C["text"]), (QtGui.QPalette.PlaceholderText, C["dim"])):
        pal.setColor(role, QtGui.QColor(col))
    app.setPalette(pal); app.setStyleSheet(theme.register_resources())
    w = Main(); w.show()
    args = list(sys.argv if argv is None else argv)
    if "--selftest" in args:
        w.resize(1600, 960); QtCore.QTimer.singleShot(1500, lambda: selftest(w, args[args.index("--selftest") + 1]))
    elif "--open-job" in args or "--view" in args:
        items = []
        if "--open-job" in args:
            try:
                res = json.load(open(os.path.join(args[args.index("--open-job") + 1], "job.json"), encoding="utf-8"))["result"]
                items += [v for v in res.get("view", []) if v.get("path") and os.path.isfile(v["path"])]
            except (OSError, ValueError, IndexError, KeyError):
                pass
        if "--view" in args:
            items += [a for a in args[args.index("--view") + 1:] if os.path.isfile(a)]
        if items:
            w.viewer.add_files(items, clear=True); w.go("viewer")
    elif len(sys.argv) > 1 and os.path.isfile(sys.argv[-1]) and sys.argv[-1].lower().endswith((".fbx", ".obj", ".glb", ".gltf")):
        w.viewer.add_files([sys.argv[-1]]); w.go("viewer")       # opened with a 3D file (Open with… / drag onto the exe)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
